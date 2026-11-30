from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import streamlit as st
import streamlit.components.v1 as components

from src.data_pipeline import (
    CURRENCY_CONFIG,
    build_clean_datasets,
    convert_from_lakhs,
    format_currency,
)
from src.stats_engine import (
    compute_correlations_and_partial,
    compute_distribution_stats,
    fit_depreciation_curves,
    predict_single_vehicle,
    run_chi_square_association,
    run_multigroup_inference,
    run_two_group_inference,
    run_two_way_anova,
    simulate_future_resale,
    train_valuation_suite,
)

st.set_page_config(
    page_title="AutoValuador | Mercado automotriz",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta editorial minimalista en tonos claros y legibles
MINIMAL_PALETTE = ["#137C73", "#203B57", "#C89748", "#758397", "#608C87", "#A96B57"]

SURVEY_SCALES = {
    "Usabilidad": [
        ("usabilidad_1", "Pude encontrar con facilidad la secci\u00f3n que necesitaba."),
        ("usabilidad_2", "La navegaci\u00f3n entre los apartados me result\u00f3 clara."),
        ("usabilidad_3", "Entend\u00ed qu\u00e9 significan los resultados y las gr\u00e1ficas."),
        ("usabilidad_4", "Pude filtrar y consultar los datos sin dificultad."),
    ],
    "Utilidad para la decisi\u00f3n": [
        ("utilidad_1", "El sistema me ayud\u00f3 a estimar un precio razonable para un veh\u00edculo."),
        ("utilidad_2", "Comparar el precio publicado con el estimado me ayud\u00f3 a detectar oportunidades."),
        ("utilidad_3", "La informaci\u00f3n de depreciaci\u00f3n me ayud\u00f3 a valorar una posible reventa."),
        ("utilidad_4", "La informaci\u00f3n presentada ser\u00eda \u00fatil para decidir una compra o venta."),
    ],
    "Transparencia y comprensi\u00f3n": [
        ("transparencia_1", "Las explicaciones estad\u00edsticas me ayudaron a comprender los resultados."),
        ("transparencia_2", "Puedo identificar qu\u00e9 factores influyen en la valoraci\u00f3n."),
        ("transparencia_3", "Los intervalos me ayudan a entender la incertidumbre de la estimaci\u00f3n."),
        ("transparencia_4", "Puedo distinguir una estimaci\u00f3n del precio real garantizado."),
    ],
}


def _alpha_from_complete_items(items: pd.DataFrame) -> float | None:
    """Calcula alfa de Cronbach sobre respuestas completas de una sola escala."""
    k = items.shape[1]
    if k < 2 or len(items) < 2:
        return None
    total_variance = float(items.sum(axis=1).var(ddof=1))
    if not np.isfinite(total_variance) or total_variance <= 0:
        return None
    item_variances = items.var(axis=0, ddof=1)
    alpha = (k / (k - 1)) * (1 - float(item_variances.sum()) / total_variance)
    return float(alpha) if np.isfinite(alpha) else None


def analyze_cronbach_scale(raw_items: pd.DataFrame) -> dict:
    """Valida respuestas 1-5, calcula alfa por escala y genera diagn\u00f3sticos por reactivo."""
    numeric = raw_items.apply(pd.to_numeric, errors="coerce")
    non_numeric = raw_items.notna() & numeric.isna()
    outside_range = numeric.notna() & ~numeric.apply(lambda col: col.between(1, 5))
    invalid_mask = non_numeric | outside_range
    clean = numeric.mask(outside_range)
    complete = clean.dropna()
    alpha = _alpha_from_complete_items(complete)
    diagnostics = []
    for item in complete.columns:
        others = complete.drop(columns=item)
        reduced_alpha = _alpha_from_complete_items(others) if others.shape[1] >= 2 else None
        corrected_total = others.sum(axis=1)
        correlation = complete[item].corr(corrected_total) if corrected_total.nunique() > 1 else np.nan
        diagnostics.append({
            "Reactivo": item,
            "Correlaci\u00f3n con resto de la escala": correlation,
            "Alfa si se retira": reduced_alpha,
        })
    return {
        "alpha": alpha,
        "complete": complete,
        "complete_n": len(complete),
        "incomplete_n": int((clean.isna().any(axis=1) & ~invalid_mask.any(axis=1)).sum()),
        "invalid_n": int(invalid_mask.any(axis=1).sum()),
        "diagnostics": pd.DataFrame(
            diagnostics,
            columns=["Reactivo", "Correlaci\u00f3n con resto de la escala", "Alfa si se retira"],
        ),
    }

# =============================================================================
# ESTILO EDITORIAL C?LIDO
# =============================================================================
st.markdown(
    """
    <style>
    :root { --ink:#172638; --muted:#687789; --paper:#F4F6F7; --surface:#FFFFFF; --line:#DCE3E8; --accent:#137C73; --nav:#142437; }
    .stApp { background:var(--paper); color:var(--ink); }
    section[data-testid="stSidebar"] { background:var(--nav); border-right:1px solid #22364B; }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label *,
    section[data-testid="stSidebar"] [data-testid="stToggle"] label,
    section[data-testid="stSidebar"] [data-testid="stToggle"] label *,
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"],
    section[data-testid="stSidebar"] [data-testid="stMetricValue"],
    section[data-testid="stSidebar"] [data-testid="stMetricDelta"],
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] summary,
    section[data-testid="stSidebar"] small { color:#EAF0F5 !important; }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#AAB8C7 !important; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius:8px; padding:.38rem .55rem; transition:background .15s ease; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#20364D; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:#1B3C4B; color:#FFFFFF !important; box-shadow:inset 3px 0 #45B5A4; }
    section[data-testid="stSidebar"] [data-baseweb="select"] > div,
    section[data-testid="stSidebar"] input { background:#FFFFFF !important; color:#172638 !important; border-color:#526477 !important; }
    section[data-testid="stSidebar"] [data-baseweb="select"] * { color:#172638 !important; }
    section[data-testid="stSidebar"] hr { border-color:#304357; }
    .block-container { padding-top:1.8rem; padding-bottom:2.6rem; max-width:1460px; }
    .hero-box { background:transparent; border:0; border-bottom:1px solid var(--line); border-radius:0; padding:.15rem 0 1.1rem; margin-bottom:1.25rem; box-shadow:none; }
    .hero-title { font-size:clamp(1.7rem,2.7vw,2.15rem); font-weight:640; color:var(--ink); margin:0 0 .25rem; letter-spacing:-.04em; }
    .hero-sub { font-size:.9rem; color:var(--muted); margin:0; line-height:1.5; max-width:850px; }
    .method-pill { display:none; }
    .kpi-card { background:#FFFFFF; border:1px solid var(--line); border-left:3px solid #137C73; border-radius:8px; padding:.85rem 1rem; box-shadow:none; height:100%; }
    .kpi-label { font-size:.67rem; font-weight:650; text-transform:uppercase; letter-spacing:.075em; color:#687789; margin-bottom:.32rem; }
    .kpi-value { font-size:1.35rem; font-weight:650; color:var(--ink); margin-bottom:.15rem; letter-spacing:-.03em; }
    .kpi-delta { font-size:.76rem; color:var(--muted); }
    .verdict-pass,.verdict-warn,.verdict-danger { border-radius:7px; padding:.7rem .85rem; margin:.45rem 0; font-size:.87rem; line-height:1.5; }
    .verdict-pass { background:#EDF6F3; border:1px solid #D5E8E2; border-left:3px solid #137C73; color:#24463F; }
    .verdict-warn { background:#FBF5E9; border:1px solid #EDE2C9; border-left:3px solid #C89748; color:#554627; }
    .verdict-danger { background:#FAF0ED; border:1px solid #EBDAD4; border-left:3px solid #A96B57; color:#5E3C34; }
    .verdict-pass code,.verdict-warn code,.verdict-danger code { background:rgba(23,38,56,.06); color:var(--ink); padding:.1rem .3rem; border-radius:4px; font-size:.82rem; }
    h1,h2,h3,h4 { color:var(--ink) !important; letter-spacing:-.025em; }
    [data-testid="stCaptionContainer"] { color:var(--muted); }
    [data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--line) !important; border-radius:9px !important; background:#FFFFFF; box-shadow:none !important; }
    div[data-testid="stSelectbox"]>div,div[data-testid="stNumberInput"]>div,div[data-testid="stTextInput"]>div { border-radius:7px; }
    .stButton>button,[data-testid="stDownloadButton"] button { border-radius:7px; font-weight:560; border-color:#CBD5DD; }
    .stButton>button[kind="primary"] { background:#137C73; border-color:#137C73; color:#FFFFFF; }
    .stButton>button:hover,[data-testid="stDownloadButton"] button:hover { border-color:#137C73; color:#137C73; }
    div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:8px; overflow:hidden; background:#FFFFFF; }
    .minimal-table-wrap { border:1px solid var(--line); border-radius:8px; overflow-x:auto; background:#FFFFFF; margin:.35rem 0 .8rem; }
    table.minimal-table { width:100%; border-collapse:collapse; font-size:.84rem; color:var(--ink); background:#FFFFFF; }
    table.minimal-table thead tr { background:#F1F4F5; border-bottom:1px solid var(--line); }
    table.minimal-table th { text-align:left; padding:.58rem .8rem; font-weight:600; font-size:.72rem; text-transform:uppercase; letter-spacing:.045em; color:#687789; white-space:nowrap; }
    table.minimal-table td { padding:.54rem .8rem; border-bottom:1px solid #E9EEF1; color:var(--ink); }
    table.minimal-table tbody tr:last-child td { border-bottom:none; }
    table.minimal-table tbody tr:hover { background:#F7F9F9; }
    .method-callout { background:#EDF5F3; border:1px solid #D5E8E2; border-left:4px solid #137C73; border-radius:8px; padding:.9rem 1rem; margin:.5rem 0 1rem; color:#172638; line-height:1.55; }
    .method-callout-muted { background:#F1F4F6; border:1px solid #DCE3E8; border-radius:8px; padding:.85rem 1rem; color:#4F6172; line-height:1.55; }
    .method-kicker { color:#137C73; text-transform:uppercase; font-size:.7rem; font-weight:700; letter-spacing:.08em; margin-bottom:.25rem; }
    [data-testid="stTabs"] button[aria-selected="true"] { color:#137C73 !important; }
    [data-testid="stTabs"] button[aria-selected="true"] p { color:#137C73 !important; }
    @media(max-width:700px) { .block-container{padding-left:1rem;padding-right:1rem}.hero-box{padding:.1rem 0 1rem}.kpi-card{padding:.75rem} }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# CACHÉ DE DATOS Y MODELOS ESTADÍSTICOS
# =============================================================================
@st.cache_data(show_spinner=False)
def cached_datasets(exclude_motos: bool, deduplicate_v3: bool):
    return build_clean_datasets(
        exclude_motorcycles_d1=exclude_motos,
        deduplicate_v3=deduplicate_v3,
    )


@st.cache_resource(show_spinner=False)
def cached_valuation_suite(exclude_motos: bool, deduplicate_v3: bool):
    _, d3, _ = cached_datasets(exclude_motos, deduplicate_v3)
    return train_valuation_suite(d3)


@st.cache_data(show_spinner=False)
def cached_depreciation_suite(exclude_motos: bool, deduplicate_v3: bool):
    d1, _, _ = cached_datasets(exclude_motos, deduplicate_v3)
    return fit_depreciation_curves(d1)


def style_fig(fig: go.Figure, height: int = 395) -> go.Figure:
    """Aplica el tema visual de la app a gr?ficas estad?sticas avanzadas."""
    fig.update_layout(
        template="plotly_white", height=height, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        margin=dict(l=28, r=24, t=78, b=48),
        font=dict(family="Inter, system-ui, -apple-system, sans-serif", color="#4F6172", size=12),
        title=dict(font=dict(color="#172638", size=14), x=0.02, y=0.98, xanchor="left", yanchor="top"),
        colorway=MINIMAL_PALETTE,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.02,
                    bgcolor="rgba(255,255,255,.9)", font=dict(color="#4F6172", size=10)),
        hoverlabel=dict(bgcolor="#172638", bordercolor="#172638", font=dict(color="#FFFFFF", size=12)),
        hovermode="closest", dragmode="zoom",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E9EEF1", linecolor="#D5DEE4", zerolinecolor="#D5DEE4",
                     tickfont=dict(color="#687789"), title_font=dict(color="#4F6172"), showspikes=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E9EEF1", linecolor="#D5DEE4", zerolinecolor="#D5DEE4",
                     tickfont=dict(color="#687789"), title_font=dict(color="#4F6172"), showspikes=False)
    return fig


def _chart_values(values):
    if values is None:
        return []
    if isinstance(values, dict) and "bdata" in values:
        return []
    if isinstance(values, np.ndarray):
        values = values.tolist()
    elif not isinstance(values, (list, tuple)):
        try:
            values = list(values)
        except TypeError:
            values = [values]
    result = []
    for value in values:
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (int, float)) and not np.isfinite(value):
            value = None
        elif not isinstance(value, (str, int, float, bool, type(None))):
            value = str(value)
        result.append(value)
    return result


def _google_chart_config(fig: go.Figure):
    """Convierte gr?ficas comunes de Plotly a tablas de Google Charts."""
    figure = fig.to_plotly_json()
    traces = figure.get("data", [])
    layout = figure.get("layout", {})
    histogram_traces = [trace for trace in traces if trace.get("type") == "histogram"]
    if histogram_traces and len(histogram_traces) == 1 and all(
        trace.get("type") in {"histogram", "box"} for trace in traces
    ):
        hist_x = _chart_values(histogram_traces[0].get("x"))
        values = [v for v in hist_x if isinstance(v, (int, float))]
        if not values:
            hist_y = _chart_values(histogram_traces[0].get("y"))
            values = [v for v in hist_y if isinstance(v, (int, float))]
        if values:
            return {"kind": "histogram", "values": values, "title": layout.get("title", {}).get("text", ""),
                    "xTitle": layout.get("xaxis", {}).get("title", {}).get("text", ""),
                    "yTitle": layout.get("yaxis", {}).get("title", {}).get("text", "")}
        return None

    traces = [trace for trace in traces if trace.get("type") in {"scatter", "bar"}]
    if not traces or len(traces) != len(figure.get("data", [])):
        return None
    columns = []
    rows = {}
    is_bar = all(trace.get("type") == "bar" for trace in traces)
    has_lines = False
    numerical_x = True
    for index, trace in enumerate(traces):
        xs, ys = _chart_values(trace.get("x")), _chart_values(trace.get("y"))
        if not xs and ys and trace.get("type") == "bar":
            xs = [str(i + 1) for i in range(len(ys))]
        if len(xs) != len(ys) or not xs:
            return None
        columns.append(str(trace.get("name") or f"Serie {index + 1}"))
        has_lines = has_lines or "lines" in str(trace.get("mode", ""))
        for x, y in zip(xs, ys):
            if x is None:
                continue
            numerical_x = numerical_x and isinstance(x, (int, float))
            key = json.dumps(x, ensure_ascii=False, sort_keys=True)
            if key not in rows:
                rows[key] = [x] + [None] * len(traces)
            rows[key][index + 1] = y
    if not rows:
        return None
    return {"kind": "bar" if is_bar else ("scatter" if numerical_x and not has_lines else "line"),
            "columns": columns, "rows": list(rows.values()), "hasLines": has_lines, "numericX": numerical_x,
            "title": layout.get("title", {}).get("text", ""),
            "xTitle": layout.get("xaxis", {}).get("title", {}).get("text", ""),
            "yTitle": layout.get("yaxis", {}).get("title", {}).get("text", "")}


def render_chart(fig: go.Figure, height: int = 395) -> None:
    """Renderiza gr?ficas comunes con Google Charts y avanzadas con Plotly."""
    config = _google_chart_config(fig)
    if config is not None:
        payload = json.dumps(config, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        html = f'''<!doctype html><html><head><meta charset="utf-8">
        <script src="https://www.gstatic.com/charts/loader.js"></script>
        <style>html,body,#chart{{margin:0;width:100%;height:100%;font-family:Arial,sans-serif}}body{{overflow:hidden}}</style>
        </head><body><div id="chart"></div><script>
        const cfg={payload};
        google.charts.load('current',{{packages:['corechart']}});
        google.charts.setOnLoadCallback(drawChart);
        function drawChart(){{
          const data=new google.visualization.DataTable();
          if(cfg.kind==='histogram'){{data.addColumn('number',cfg.xTitle||'Valor');data.addRows(cfg.values.map(v=>[v]));}}
          else{{data.addColumn(cfg.numericX?'number':'string',cfg.xTitle||'');cfg.columns.forEach(c=>data.addColumn('number',c));data.addRows(cfg.rows);}}
          const options={{
            backgroundColor:'transparent',fontName:'Arial',fontSize:11,
            title:cfg.title||'',titleTextStyle:{{color:'#172638',fontSize:14,bold:false}},
            legend:cfg.columns&&cfg.columns.length>1?{{position:'top',textStyle:{{color:'#687789',fontSize:10}}}}:{{position:'none'}},
            chartArea:{{left:62,top:cfg.title?42:22,width:'84%',height:'72%'}},
            hAxis:{{title:cfg.xTitle||'',textStyle:{{color:'#687789',fontSize:10}},titleTextStyle:{{color:'#4F6172',fontSize:11}},gridlines:{{color:'#EDF0F4'}},baselineColor:'#DDE3EB'}},
            vAxis:{{title:cfg.yTitle||'',textStyle:{{color:'#687789',fontSize:10}},titleTextStyle:{{color:'#4F6172',fontSize:11}},gridlines:{{color:'#EDF0F4'}},baselineColor:'#DDE3EB'}},
            colors:['#137C73','#203B57','#C89748','#758397','#608C87','#A96B57'],
            pointSize:cfg.kind==='scatter'?3:0,lineWidth:2,areaOpacity:0.12,
            tooltip:{{textStyle:{{fontSize:11}}}}
          }};
          let chart;
          if(cfg.kind==='histogram')chart=new google.visualization.Histogram(document.getElementById('chart'));
          else if(cfg.kind==='bar')chart=new google.visualization.ColumnChart(document.getElementById('chart'));
          else if(cfg.kind==='scatter')chart=new google.visualization.ScatterChart(document.getElementById('chart'));
          else chart=new google.visualization.LineChart(document.getElementById('chart'));
          chart.draw(data,options);
          window.addEventListener('resize',()=>chart.draw(data,options));
        }}
        </script></body></html>'''
        components.html(html, height=height, scrolling=False)
        return
    st.plotly_chart(
        style_fig(fig, height), width="stretch", theme=None,
        config={"displaylogo": False, "displayModeBar": False, "scrollZoom": False,
                "toImageButtonOptions": {"format": "png", "filename": "autovalor-grafica", "scale": 2}},
    )

def compact_deal_legend(fig: go.Figure) -> go.Figure:
    """Acorta las categorías extensas en la leyenda de las gráficas de oportunidades."""
    short_names = (
        ("Ganga Estad", "Ganga"),
        ("Precio Justo", "Precio justo"),
        ("Sobreprecio", "Sobreprecio"),
        ("Anomal", "Anomalia"),
    )
    for trace in fig.data:
        original_name = str(trace.name or "")
        for prefix, short_name in short_names:
            if original_name.startswith(prefix):
                trace.name = short_name
                trace.legendgroup = short_name
                break
    return fig



def render_clean_table(df: pd.DataFrame, max_height: int | None = None) -> None:
    """Renderiza tablas resumen con estética clara minimalista garantizada."""
    if max_height is not None and len(df) > 12:
        styled = df.style.set_properties(
            **{
                "background-color": "#FFFFFF",
                "color": "#182230",
                "border-color": "#E3E8EF",
            }
        )
        st.dataframe(styled, width="stretch", hide_index=True, height=max_height)
        return

    html_tbl = df.to_html(index=False, classes="minimal-table", border=0)
    st.markdown(f'<div class="minimal-table-wrap">{html_tbl}</div>', unsafe_allow_html=True)


def render_kpi(label: str, value: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# BARRA LATERAL DE CONFIGURACIÓN GLOBAL
# =============================================================================
with st.sidebar:
    st.markdown("### AutoValuador")
    st.caption("Mercado automotriz")
    active_section = st.radio(
        "Secciones",
        ["Datos", "Tasador", "Oportunidades", "Depreciacion", "Hipotesis", "Metodos", "Encuesta"],
        format_func=lambda section: {
            "Datos": "Datos",
            "Tasador": "Tasador",
            "Oportunidades": "Mercado",
            "Depreciacion": "Depreciaci\u00f3n",
            "Hipotesis": "An\u00e1lisis estad\u00edstico",
            "Metodos": "M\u00e9todos",
            "Encuesta": "Encuesta",
        }[section],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("#### Preferencias")
    currency = st.selectbox(
        "Divisa de visualización",
        options=list(CURRENCY_CONFIG.keys()),
        format_func=lambda k: CURRENCY_CONFIG[k]["label"],
        index=0,
    )

    default_rate = CURRENCY_CONFIG[currency]["factor_from_lakhs"]
    with st.expander("Ajustar tipo de cambio", expanded=False):
        custom_factor = st.number_input(
            f"Equivalencia de 1 Lakh INR en {currency}",
            min_value=0.01,
            value=float(default_rate),
            step=100.0 if currency == "MXN" else (10.0 if currency == "USD" else 0.1),
        )

    st.markdown("---")
    st.markdown("#### Datos")
    exclude_motos = st.toggle(
        "Aislar automóviles en car data.csv",
        value=True,
        help="Filtra las motocicletas infiltradas en car data.csv (Royal Enfield, KTM, Bajaj, Yamaha, etc.) para no sesgar las curvas de depreciación automotriz.",
    )
    deduplicate_v3 = st.toggle(
        "Quitar duplicados",
        value=True,
        help="Remueve 1,202 registros idénticos re-publicados por agencias para evitar sobreajuste.",
    )

    with st.spinner("Actualizando modelos estadísticos..."):
        d1_df, d3_df, audit = cached_datasets(exclude_motos, deduplicate_v3)
        val_suite = cached_valuation_suite(exclude_motos, deduplicate_v3)
        dep_suite = cached_depreciation_suite(exclude_motos, deduplicate_v3)

    st.markdown("---")
    st.markdown("#### Muestra")
    st.caption("Conjunto de datos activo")
    st.metric("Mercado (v3)", f"{len(d3_df):,} autos", f"-{audit.d3_duplicates_removed:,} duplicados")
    st.metric(
        "Depreciación (car data)",
        f"{len(d1_df):,} unidades",
        f"-{audit.d1_motorcycles_detected} motos filtradas" if exclude_motos else "Incluye motos",
    )


def fmt_money(lakhs_val: float) -> str:
    return format_currency(lakhs_val, currency, custom_factor)


def to_money(lakhs_series_or_val):
    return convert_from_lakhs(lakhs_series_or_val, currency, custom_factor)


# =============================================================================
# ENCABEZADO PRINCIPAL
# =============================================================================
section_titles = {
    "Datos": "Calidad de datos",
    "Tasador": "Tasador inteligente",
    "Oportunidades": "Oportunidades de mercado",
    "Depreciacion": "Analisis de depreciacion",
    "Hipotesis": "Laboratorio de hipotesis",
    "Metodos": "M\u00e9todos estad\u00edsticos",
    "Encuesta": "Encuesta y fiabilidad",
}
section_descriptions = {
    "Datos": "Calidad y distribuci\u00f3n de la muestra.",
    "Tasador": "Estimaci\u00f3n del valor de un veh\u00edculo.",
    "Oportunidades": "Veh\u00edculos con precios fuera de referencia.",
    "Depreciacion": "Depreciaci\u00f3n y escenarios de reventa.",
    "Hipotesis": "Pruebas estad\u00edsticas para preguntas de negocio.",
    "Metodos": "Gu\u00eda paso a paso de los m\u00e9todos y criterios del sistema.",
    "Encuesta": "Cuestionario de evaluaci\u00f3n del sistema y fiabilidad de sus escalas.",
}
st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">{section_titles[active_section]}</div>
        <p class="hero-sub">{section_descriptions[active_section]}</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# MÓDULO 1: CALIDAD DE DATOS Y EDA ESTADÍSTICO
# =============================================================================
if active_section == "Datos":
    st.subheader("Calidad de datos")
    st.caption("Limpieza, consistencia y distribuci\u00f3n de los registros.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi(
            "Registros Únicos (v3)",
            f"{audit.d3_clean_rows:,}",
            f"De {audit.d3_raw_rows:,} crudos ({audit.d3_duplicates_removed:,} duplicados)",
        )
    with c2:
        total_imp = sum(audit.d3_imputed_counts.values())
        render_kpi(
            "Imputación Estratificada",
            f"{total_imp:,} celdas",
            f"Incluye {audit.d3_zero_mileage_fixed} consumos '0.0' y {audit.d3_malformed_power_fixed} ' bhp'",
        )
    with c3:
        render_kpi(
            "Motos Filtradas (car data)",
            f"{audit.d1_motorcycles_detected} unidades",
            f"Muestra limpia: {audit.d1_clean_rows} automóviles" if exclude_motos else "Actualmente incluidas",
        )
    with c4:
        render_kpi(
            "Valores Atípicos (v3)",
            f"{audit.d3_iqr_outliers:,} IQR · {audit.d3_zscore_outliers:,} Z>3",
            "Criterio de Tukey (1.5×IQR) vs Z-Score",
        )

    st.markdown("#### Estadística Descriptiva e Inferencial por Variable")
    col_sel1, col_sel2 = st.columns([1, 1.8])
    with col_sel1:
        eda_source = st.radio(
            "Dataset a inspeccionar",
            options=["Mercado Extendido (Car details v3)", "Depreciación Exacta (car data.csv)"],
            index=0,
        )
    active_eda_df = d3_df if "v3" in eda_source else d1_df

    if "v3" in eda_source:
        var_map = {
            f"Precio de Venta ({currency})": to_money(d3_df["selling_price_lakhs"]),
            "ln(Precio) Transformado": d3_df["log_selling_price"],
            "Kilometraje Recorrido (km)": d3_df["km_driven"],
            "Antigüedad (años)": d3_df["age_years"],
            "Potencia Máxima (BHP)": d3_df["max_power_bhp"],
            "Cilindrada Motor (CC)": d3_df["engine_cc"],
            "Rendimiento (km/l)": d3_df["mileage_kmpl"],
        }
    else:
        var_map = {
            f"Precio de Reventa ({currency})": to_money(d1_df["selling_price_lakhs"]),
            f"Precio Agencia Nuevo ({currency})": to_money(d1_df["present_price_lakhs"]),
            "Depreciación Acumulada (%)": d1_df["depreciation_pct"],
            "Tasa Depreciación Anual (%)": d1_df["annual_depr_rate_pct"],
            "Kilometraje Recorrido (km)": d1_df["km_driven"],
            "Antigüedad (años)": d1_df["age_years"],
        }

    with col_sel2:
        selected_var_label = st.selectbox("Variable para gráfico Q-Q y análisis de extremos", list(var_map.keys()), index=0)

    stats_rows = []
    for label, ser in var_map.items():
        st_dict = compute_distribution_stats(ser, label)
        stats_rows.append(
            {
                "Variable": label,
                "n": f"{st_dict['n']:,}",
                "Media": f"{st_dict['mean']:,.2f}",
                "IC 95% Media": f"[{st_dict['ci95_low']:,.2f}, {st_dict['ci95_high']:,.2f}]",
                "Mediana": f"{st_dict['median']:,.2f}",
                "IQR": f"{st_dict['iqr']:,.2f}",
                "Asimetría": f"{st_dict['skewness']:.3f}",
                "Curtosis": f"{st_dict['kurtosis']:.3f}",
                "CV (%)": f"{st_dict['cv_pct']:.1f}%",
                "Shapiro W": f"{st_dict['shapiro_w']:.4f}",
                "Normalidad": "Sí" if st_dict["is_normal_005"] else "No (Sesgada)",
            }
        )
    render_clean_table(pd.DataFrame(stats_rows))

    g1, g2 = st.columns(2)
    with g1:
        raw_price_conv = to_money(active_eda_df["selling_price_lakhs"])
        fig_hist = px.histogram(
            x=raw_price_conv,
            nbins=50,
            marginal="box",
            title=f"Distribución Original del Precio ({currency}) — Asimetría Positiva",
            labels={"x": f"Precio ({currency})", "y": "Frecuencia"},
            color_discrete_sequence=["#137C73"],
        )
        fig_hist.update_traces(marker_line_color="#FFFFFF", marker_line_width=0.6, opacity=0.88, selector=dict(type="histogram"))
        render_chart(fig_hist, 375)

    with g2:
        fig_log = px.histogram(
            x=active_eda_df["log_selling_price"],
            nbins=50,
            marginal="box",
            title="Transformación Logarítmica ln(Precio) — Varianza Estabilizada",
            labels={"x": "ln(Precio en Lakhs)", "y": "Frecuencia"},
            color_discrete_sequence=["#203B57"],
        )
        fig_log.update_traces(marker_line_color="#FFFFFF", marker_line_width=0.6, opacity=0.88, selector=dict(type="histogram"))
        render_chart(fig_log, 375)

    q_col1, q_col2 = st.columns(2)
    chosen_series = pd.Series(var_map[selected_var_label]).dropna()
    with q_col1:
        samp_qq = chosen_series.sample(min(len(chosen_series), 1500), random_state=42)
        (osm, osr), (slope, intercept, r_qq) = stats.probplot(samp_qq.to_numpy(dtype=float), dist="norm")
        fig_qq = go.Figure()
        fig_qq.add_trace(
            go.Scatter(
                x=osm,
                y=osr,
                mode="markers",
                name="Cuantiles Empíricos",
                marker=dict(color="#137C73", size=5, opacity=0.6),
            )
        )
        line_x = np.array([np.min(osm), np.max(osm)])
        fig_qq.add_trace(
            go.Scatter(
                x=line_x,
                y=slope * line_x + intercept,
                mode="lines",
                name=f"Ajuste Normal (R={r_qq:.3f})",
                line=dict(color="#A96B57", width=2, dash="dash"),
            )
        )
        fig_qq.update_layout(
            title=f"Gráfico Q-Q de Normalidad: {selected_var_label}",
            xaxis_title="Cuantiles Teóricos N(0, 1)",
            yaxis_title="Cuantiles Observados",
        )
        render_chart(fig_qq, 365)

    with q_col2:
        q1_v, q3_v = chosen_series.quantile(0.25), chosen_series.quantile(0.75)
        iqr_v = q3_v - q1_v
        up_tukey = q3_v + 1.5 * iqr_v
        mean_v, sd_v = chosen_series.mean(), chosen_series.std(ddof=1)
        up_z3 = mean_v + 3.0 * sd_v

        fig_out = px.box(
            y=chosen_series,
            points="outliers",
            title=f"Detección de Valores Extremos (IQR vs Z-Score): {selected_var_label}",
            labels={"y": selected_var_label},
            color_discrete_sequence=["#758397"],
        )
        fig_out.add_hline(
            y=float(up_tukey),
            line_dash="dot",
            line_color="#C89748",
            annotation_text="Tukey Q3 + 1.5×IQR",
            annotation_font_color="#137C73",
        )
        fig_out.add_hline(
            y=float(up_z3),
            line_dash="dash",
            line_color="#A96B57",
            annotation_text="Z-Score (+3σ)",
            annotation_font_color="#5C4540",
        )
        render_chart(fig_out, 365)


# =============================================================================
# MÓDULO 2: TASADOR INTELIGENTE (OLS + ALGORITMOS ML)
# =============================================================================
elif active_section == "Tasador":
    st.subheader("Estimaci\u00f3n del veh\u00edculo")
    st.caption("Estimaci\u00f3n con modelos estad\u00edsticos y de aprendizaje autom\u00e1tico.")

    brands_sorted = sorted(d3_df["brand"].unique().tolist())
    default_brand_idx = brands_sorted.index("Hyundai") if "Hyundai" in brands_sorted else 0

    with st.container(border=True):
        st.markdown("##### Parámetros del Vehículo")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            in_brand = st.selectbox("Marca", brands_sorted, index=default_brand_idx)
            brand_sub = d3_df[d3_df["brand"] == in_brand]
            inferred_tier = str(brand_sub["brand_tier"].mode().iloc[0])
            in_year = st.slider("Año del modelo", min_value=2002, max_value=2020, value=2017)
            in_age = max(2020.5 - float(in_year), 0.5)

        with f2:
            in_fuel = st.selectbox("Combustible", ["Petrol", "Diesel", "CNG", "LPG"], index=0)
            in_trans = st.selectbox("Transmisión", ["Manual", "Automatic"], index=0)
            in_seller = st.selectbox("Tipo de Vendedor", ["Individual", "Dealer", "Trustmark Dealer"], index=0)

        with f3:
            def_pow = float(brand_sub["max_power_bhp"].median()) if len(brand_sub) > 0 else 85.0
            def_eng = float(brand_sub["engine_cc"].median()) if len(brand_sub) > 0 else 1200.0
            in_km = st.number_input("Kilometraje recorrido (km)", min_value=500, max_value=400000, value=45000, step=2500)
            in_power = st.number_input("Potencia máxima (BHP)", min_value=35.0, max_value=450.0, value=round(def_pow, 1), step=5.0)
            in_engine = st.number_input("Cilindrada (CC)", min_value=600.0, max_value=5000.0, value=round(def_eng, 0), step=100.0)

        with f4:
            def_mil = float(brand_sub["mileage_kmpl"].median()) if len(brand_sub) > 0 else 18.5
            in_mileage = st.number_input("Rendimiento (km/l)", min_value=6.0, max_value=38.0, value=round(def_mil, 1), step=0.5)
            owner_labels = {
                1: "Primer Dueño",
                2: "Segundo Dueño",
                3: "Tercer Dueño",
                4: "Cuarto Dueño o más",
                0: "Auto Demo Agencia",
            }
            in_owner = st.selectbox("Historial de Dueños", options=[1, 2, 3, 4, 0], format_func=lambda x: owner_labels[x], index=0)
            asking_input = st.number_input(
                f"Precio publicado a evaluar ({currency}) [Opcional]",
                min_value=0.0,
                value=0.0,
                step=5000.0 if currency == "MXN" else (250.0 if currency == "USD" else 0.25),
                help="Ingresa un precio ofertado para diagnosticar si está subvaluado, en rango justo o con sobreprecio.",
            )

    specs = {
        "brand": in_brand,
        "brand_tier": inferred_tier,
        "age_years": in_age,
        "km_driven": float(in_km),
        "fuel": in_fuel,
        "transmission": in_trans,
        "seller_type": in_seller,
        "owner_rank": int(in_owner),
        "max_power_bhp": float(in_power),
        "engine_cc": float(in_engine),
        "mileage_kmpl": float(in_mileage),
    }
    pred_res = predict_single_vehicle(val_suite, specs)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi(
            "Valor Justo Consenso",
            fmt_money(pred_res["consensus_lakhs"]),
            f"Segmento: {inferred_tier}",
        )
    with k2:
        render_kpi(
            "Banda de Negociación",
            f"{fmt_money(pred_res['negotiation_low_lakhs'])} – {fmt_money(pred_res['negotiation_high_lakhs'])}",
            "Rango táctico compra / venta",
        )
    with k3:
        render_kpi(
            "Estimación Econométrica OLS",
            fmt_money(pred_res["ols_lakhs"]),
            f"IC 95% Media: [{fmt_money(pred_res['ci95_mean_low_lakhs'])}, {fmt_money(pred_res['ci95_mean_high_lakhs'])}]",
        )
    with k4:
        render_kpi(
            "Ensambles ML",
            f"RF: {fmt_money(pred_res['rf_lakhs'])}",
            f"Boosting: {fmt_money(pred_res['gb_lakhs'])}",
        )

    if asking_input > 0:
        asking_lakhs = asking_input / custom_factor
        diff_lakhs = pred_res["consensus_lakhs"] - asking_lakhs
        diff_pct = (diff_lakhs / pred_res["consensus_lakhs"]) * 100.0
        if asking_lakhs < pred_res["negotiation_low_lakhs"]:
            st.markdown(
                f"""<div class="verdict-pass">
                <b>Oportunidad de Compra (Subvaluado):</b> El precio ofertado (<b>{fmt_money(asking_lakhs)}</b>) se sitúa
                <b>{diff_pct:.1f}% por debajo</b> de su valor esperado ({fmt_money(pred_res['consensus_lakhs'])}),
                con un ahorro potencial de <b>{fmt_money(diff_lakhs)}</b>.
                </div>""",
                unsafe_allow_html=True,
            )
        elif asking_lakhs <= pred_res["negotiation_high_lakhs"]:
            st.markdown(
                f"""<div class="verdict-warn">
                <b>Precio en Banda Justa de Mercado:</b> El precio ofertado (<b>{fmt_money(asking_lakhs)}</b>)
                está dentro del intervalo estadístico esperado (variación de <b>{-diff_pct:+.1f}%</b> respecto al consenso).
                Objetivo sugerido de negociación: <b>{fmt_money(pred_res['negotiation_low_lakhs'])}</b>.
                </div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class="verdict-danger">
                <b>Sobreprecio Detectado:</b> El precio solicitado (<b>{fmt_money(asking_lakhs)}</b>) supera el límite superior
                razonable por <b>{fmt_money(asking_lakhs - pred_res['negotiation_high_lakhs'])}</b>
                (<b>{-diff_pct:.1f}% sobre el valor justo</b>).
                </div>""",
                unsafe_allow_html=True,
            )

    v_col1, v_col2 = st.columns([1.1, 1.0])
    with v_col1:
        cdf = pred_res["contributions_df"].copy()
        cdf["Efecto"] = np.where(cdf["Efecto_Multiplicador_Pct"] >= 0, "Aporta Valor", "Resta Valor")
        fig_imp = px.bar(
            cdf,
            x="Efecto_Multiplicador_Pct",
            y="Factor",
            orientation="h",
            color="Efecto",
            color_discrete_map={"Aporta Valor": "#137C73", "Resta Valor": "#A96B57"},
            title="Desglose Econométrico sobre el Precio (%)",
            labels={"Efecto_Multiplicador_Pct": "Impacto Multiplicativo (%)", "Factor": ""},
        )
        fig_imp.update_traces(opacity=0.88)
        render_chart(fig_imp, 385)

    with v_col2:
        cv_df = val_suite.cv_comparison_df.copy().sort_values("R2_CV_Promedio", ascending=True)
        fig_cv = px.bar(
            cv_df,
            x="R2_CV_Promedio",
            y="Algoritmo",
            orientation="h",
            error_x="R2_CV_SD",
            text=cv_df["R2_CV_Promedio"].map(lambda v: f"R² = {v:.3f}"),
            title="Comparativa de Algoritmos (5-Fold Cross-Validation)",
            labels={"R2_CV_Promedio": "R² Promedio fuera de muestra", "Algoritmo": ""},
            color_discrete_sequence=["#137C73"],
        )
        fig_cv.update_traces(textposition="inside", insidetextanchor="middle", textfont=dict(color="#FFFFFF", size=11), opacity=0.9)
        fig_cv.update_xaxes(range=[0.70, 0.96])
        render_chart(fig_cv, 385)

    with st.expander("Diagnóstico Econométrico Completo (Coeficientes OLS, p-values y VIF)", expanded=False):
        m = val_suite.model_metrics
        st.markdown(
            f"**Ajuste Global OLS (`ln Precio`):** `R² = {m['r2']:.4f}` · `R² Ajustado = {m['r2_adj']:.4f}` · "
            f"`F = {m['f_stat']:.1f} (p < 1e-16)` · `AIC = {m['aic']:.1f}` · "
            f"**Consenso en escala real:** `R² = {m['hybrid_r2_real']:.4f}`, `MAPE = {m['hybrid_mape_pct']:.1f}%`"
        )
        ec1, ec2 = st.columns([1.45, 1.0])
        with ec1:
            st.markdown("###### Coeficientes de Regresión Múltiple (OLS)")
            disp_coef = val_suite.coef_table[
                ["descripcion", "coef_log", "impacto_pct", "std_err", "t_stat", "p_value", "significativo"]
            ].copy()
            disp_coef["significativo"] = np.where(disp_coef["significativo"], "Sí", "No")
            disp_coef = disp_coef.rename(
                columns={
                    "descripcion": "Variable Explicativa",
                    "coef_log": "Beta (log)",
                    "impacto_pct": "Efecto (%)",
                    "std_err": "Error Est.",
                    "t_stat": "Estadístico t",
                    "p_value": "p-value",
                    "significativo": "Sig. (p<0.05)",
                }
            ).round(4)
            render_clean_table(disp_coef)
        with ec2:
            st.markdown("###### Factor de Inflación de la Varianza (VIF)")
            disp_vif = val_suite.vif_table.rename(
                columns={"variable": "Variable", "vif": "VIF", "diagnostico": "Diagnóstico"}
            )[["Variable", "VIF", "Diagnóstico"]].round(2)
            render_clean_table(disp_vif)


# =============================================================================
# MÓDULO 3: ESCÁNER DE OPORTUNIDADES Y DETECTOR DE ANOMALÍAS
# =============================================================================
elif active_section == "Oportunidades":
    st.subheader("Oportunidades de mercado")
    st.caption("Precios publicados frente a valores estimados.")

    cat_df = val_suite.scored_catalog.copy()
    cat_df["precio_publicado_div"] = to_money(cat_df["selling_price_lakhs"])
    cat_df["valor_justo_div"] = to_money(cat_df["fair_price_lakhs"])
    cat_df["ahorro_estimado_div"] = to_money(cat_df["savings_lakhs"])

    max_price_slider = float(np.percentile(cat_df["precio_publicado_div"], 98))
    default_budget = float(np.percentile(cat_df["precio_publicado_div"], 75))

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        max_budget = st.slider(
            f"Presupuesto Máximo ({currency})",
            min_value=float(cat_df["precio_publicado_div"].min()),
            max_value=float(max_price_slider),
            value=float(default_budget),
        )
    with sc2:
        sel_brands_deal = st.multiselect("Filtrar Marcas (vacío = todas)", sorted(cat_df["brand"].unique().tolist()))
    with sc3:
        sel_trans_deal = st.multiselect("Transmisión", ["Manual", "Automatic"], default=["Manual", "Automatic"])
    with sc4:
        max_age_deal = st.slider("Antigüedad máxima (años)", min_value=1, max_value=20, value=10)

    filt = (
        (cat_df["precio_publicado_div"] <= max_budget)
        & (cat_df["transmission"].isin(sel_trans_deal))
        & (cat_df["age_years"] <= max_age_deal + 0.6)
    )
    if sel_brands_deal:
        filt = filt & (cat_df["brand"].isin(sel_brands_deal))

    filtered_deals = cat_df.loc[filt].copy()
    bargains_df = filtered_deals[filtered_deals["deal_category"] == "Ganga Estadística (Subvaluado)"].sort_values(
        "savings_lakhs", ascending=False
    )

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        render_kpi("Vehículos Filtrados", f"{len(filtered_deals):,}", "Dentro de presupuesto y edad")
    with b2:
        render_kpi(
            "Gangas Estadísticas",
            f"{len(bargains_df):,}",
            f"{(len(bargains_df)/max(len(filtered_deals),1))*100:.1f}% del subconjunto",
        )
    with b3:
        avg_sav = bargains_df["savings_lakhs"].mean() if len(bargains_df) > 0 else 0.0
        render_kpi("Ahorro Promedio", fmt_money(avg_sav), "En unidades subvaluadas")
    with b4:
        anom_n = int((filtered_deals["deal_category"] == "Anomalía / Revisión Mecánica").sum())
        render_kpi("Observaciones Influyentes", f"{anom_n:,}", "|r_i| > 2.8 o Cook elevado")

    p1, p2 = st.columns(2)
    color_map_deals = {
        "Ganga Estadística (Subvaluado)": "#203B57",
        "Precio Justo de Mercado": "#ADB8BF",
        "Sobreprecio (Sobrevaluado)": "#C89748",
        "Anomalía / Revisión Mecánica": "#A96B57",
    }
    sample_scatter = (
        filtered_deals.sample(min(len(filtered_deals), 1800), random_state=42)
        if len(filtered_deals) > 0
        else filtered_deals
    )

    with p1:
        if len(sample_scatter) > 0:
            fig_sc = px.scatter(
                sample_scatter,
                x="valor_justo_div",
                y="precio_publicado_div",
                color="deal_category",
                color_discrete_map=color_map_deals,
                hover_name="name",
                hover_data={"year": True, "km_driven": ":,", "discount_pct": ":.1f"},
                title=f"Precio Publicado vs Valor Justo Esperado ({currency})",
                labels={
                    "valor_justo_div": f"Valor Justo Esperado ({currency})",
                    "precio_publicado_div": f"Precio Publicado ({currency})",
                    "deal_category": "Clasificación",
                },
                opacity=0.72,
            )
            max_axis = float(max(sample_scatter["valor_justo_div"].max(), sample_scatter["precio_publicado_div"].max()))
            fig_sc.add_trace(
                go.Scatter(
                    x=[0, max_axis],
                    y=[0, max_axis],
                    mode="lines",
                    name="Equidad 45°",
                    line=dict(color="#203B57", dash="dash", width=1.4),
                )
            )
            compact_deal_legend(fig_sc)
            render_chart(fig_sc, 400)
        else:
            st.info("Ajusta los filtros para mostrar resultados.")

    with p2:
        if len(sample_scatter) > 0:
            fig_cook = px.scatter(
                sample_scatter,
                x="studentized_resid",
                y="cooks_distance",
                color="deal_category",
                color_discrete_map=color_map_deals,
                hover_name="name",
                title="Residual Estudentizado vs Distancia de Cook",
                labels={
                    "studentized_resid": "Residual Estudentizado (σ)",
                    "cooks_distance": "Distancia de Cook",
                    "deal_category": "Clasificación",
                },
                opacity=0.72,
            )
            compact_deal_legend(fig_cook)
            fig_cook.add_hline(
                y=val_suite.model_metrics["cook_threshold"],
                line_dash="dot",
                line_color="#A96B57",
                annotation_text="Umbral 4/n",
                annotation_font_color="#5C4540",
            )
            fig_cook.add_vline(x=-0.85, line_dash="dash", line_color="#203B57")
            fig_cook.add_vline(x=0.85, line_dash="dash", line_color="#C89748")
            render_chart(fig_cook, 400)

    st.markdown("#### Oportunidades por ahorro")
    top_table = bargains_df[
        [
            "name",
            "year",
            "fuel",
            "transmission",
            "km_driven",
            "max_power_bhp",
            "precio_publicado_div",
            "valor_justo_div",
            "ahorro_estimado_div",
            "discount_pct",
            "studentized_resid",
        ]
    ].head(30).rename(
        columns={
            "name": "Vehículo",
            "year": "Año",
            "fuel": "Combustible",
            "transmission": "Transmisión",
            "km_driven": "Kilometraje",
            "max_power_bhp": "Potencia (BHP)",
            "precio_publicado_div": f"Precio Publicado ({currency})",
            "valor_justo_div": f"Valor Justo ({currency})",
            "ahorro_estimado_div": f"Ahorro Estimado ({currency})",
            "discount_pct": "Descuento (%)",
            "studentized_resid": "Residual (z)",
        }
    ).round(2)
    render_clean_table(top_table, max_height=420)

    csv_bytes = top_table.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Descargar listado de oportunidades (CSV)",
        data=csv_bytes,
        file_name=f"oportunidades_autos_{currency.lower()}.csv",
        mime="text/csv",
    )


# =============================================================================
# MÓDULO 4: SIMULADOR ACTUARIAL DE DEPRECIACIÓN (DEPRECIALAB)
# =============================================================================
elif active_section == "Depreciacion":
    st.subheader("Depreciaci\u00f3n y reventa")
    st.caption("Evoluci\u00f3n del valor y proyecci\u00f3n de reventa.")

    d_k1, d_k2, d_k3, d_k4 = st.columns(4)
    with d_k1:
        render_kpi(
            "Tasa Anual Compuesta",
            f"{dep_suite['annual_loss_pct']:.2f}% / año",
            f"λ = {dep_suite['lambda']:.4f} ± {dep_suite['lambda_se']:.4f}",
        )
    with d_k2:
        render_kpi(
            "Vida Media Financiera",
            f"{dep_suite['half_life_years']:.1f} años",
            "Edad en que pierde 50% de su valor",
        )
    with d_k3:
        render_kpi(
            "Punto Óptimo ('Sweet Spot')",
            f"{dep_suite['sweet_spot_age']:.1f} años",
            f"Retiene ~{dep_suite['sweet_spot_retention_pct']:.0f}% evitando la caída inicial",
        )
    with d_k4:
        render_kpi(
            "Bondad de Ajuste",
            f"R² = {dep_suite['r2_exp']:.3f}",
            f"Muestra n = {len(d1_df)} automóviles",
        )

    dc1, dc2 = st.columns([1.2, 1.0])
    curve_df = dep_suite["curve_df"]

    with dc1:
        fig_dep = go.Figure()
        fig_dep.add_trace(
            go.Scatter(
                x=d1_df["age_years"],
                y=d1_df["retention_pct"],
                mode="markers",
                name="Observaciones",
                text=d1_df["Car_Name"],
                marker=dict(color="#ADB8BF", size=6.5, opacity=0.6),
            )
        )
        fig_dep.add_trace(
            go.Scatter(
                x=curve_df["age_years"],
                y=curve_df["retention_pct"],
                mode="lines",
                name="Curva Exponencial V(t)/V₀",
                line=dict(color="#137C73", width=2.8),
            )
        )
        fig_dep.add_trace(
            go.Scatter(
                x=curve_df["age_years"],
                y=curve_df["marginal_annual_drop_pct"],
                mode="lines",
                name="Pérdida Marginal Anual |dV/dt| (%)",
                line=dict(color="#C89748", width=2, dash="dot"),
            )
        )
        sweet_x = dep_suite["sweet_spot_age"]
        fig_dep.add_vrect(
            x0=max(sweet_x - 0.8, 0.5),
            x1=sweet_x + 0.8,
            fillcolor="#203B57",
            opacity=0.10,
            line_width=0,
            annotation_text=f"Zona Óptima ({sweet_x:.1f} años)",
            annotation_position="top right",
            annotation_font_color="#203B57",
        )
        fig_dep.update_layout(
            title="Curva Actuarial de Retención y Zona Óptima de Compra",
            xaxis_title="Antigüedad del Vehículo (Años)",
            yaxis_title="Porcentaje respecto a Precio Nuevo (%)",
        )
        render_chart(fig_dep, 400)

    with dc2:
        seg_dim = st.radio(
            "Comparar curvas de retención por:",
            options=["Fuel_Type", "Transmission"],
            format_func=lambda x: "Tipo de Combustible" if x == "Fuel_Type" else "Tipo de Transmisión",
            horizontal=True,
        )
        seg_sub = dep_suite["segment_curves_df"]
        seg_sub = seg_sub[seg_sub["dimension"] == seg_dim]
        fig_seg = px.line(
            seg_sub,
            x="age_years",
            y="retention_pct",
            color="segmento",
            color_discrete_sequence=MINIMAL_PALETTE,
            title="Retención de Valor por Segmento",
            labels={
                "age_years": "Antigüedad (Años)",
                "retention_pct": "Valor Retenido (%)",
                "segmento": "Segmento",
            },
        )
        fig_seg.update_traces(line=dict(width=2.6))
        render_chart(fig_seg, 345)

    st.markdown("---")
    st.markdown("#### Proyecci\u00f3n de reventa")
    sim_c1, sim_c2 = st.columns([1.0, 1.45])
    with sim_c1:
        default_car_val = float(convert_from_lakhs(5.5, currency, custom_factor))
        sim_price_input = st.number_input(
            f"Valor actual de tu vehículo ({currency})",
            min_value=float(convert_from_lakhs(0.8, currency, custom_factor)),
            max_value=float(convert_from_lakhs(80.0, currency, custom_factor)),
            value=default_car_val,
            step=10000.0 if currency == "MXN" else (500.0 if currency == "USD" else 0.5),
        )
        sim_age = st.slider("Edad actual del vehículo (años)", min_value=0, max_value=12, value=3)
        sim_km_yr = st.slider("Uso anual planeado (km / año)", min_value=3000, max_value=45000, value=15000, step=1000)
        sc_a, sc_b, sc_c = st.columns(3)
        with sc_a:
            sim_fuel = st.selectbox("Combustible ", ["Petrol", "Diesel", "CNG"], index=0)
        with sc_b:
            sim_trans = st.selectbox("Transmisión ", ["Manual", "Automatic"], index=0)
        with sc_c:
            sim_horizon = st.slider("Horizonte (años)", 2, 7, 5)

        sim_lakhs = sim_price_input / custom_factor
        proj_df = simulate_future_resale(
            d1_df,
            current_price_lakhs=sim_lakhs,
            current_age_years=float(sim_age),
            annual_km_planned=float(sim_km_yr),
            fuel_type=sim_fuel,
            transmission=sim_trans,
            horizon_years=int(sim_horizon),
        )
        end_row = proj_df.iloc[-1]
        st.markdown(
            f"""<div class="verdict-warn">
            <b>Proyección a {sim_horizon} años:</b> Valor estimado de reventa <b>{fmt_money(end_row['valor_esperado_lakhs'])}</b>
            (retiene <b>{end_row['retencion_respecto_hoy_pct']:.1f}%</b> de su valor hoy).<br>
            Costo patrimonial promedio por depreciación: <b>{fmt_money(end_row['costo_mensual_depreciacion_lakhs'])} / mes</b>.
            </div>""",
            unsafe_allow_html=True,
        )

    with sim_c2:
        proj_plot = proj_df.copy()
        proj_plot["val_div"] = to_money(proj_plot["valor_esperado_lakhs"])
        proj_plot["low_div"] = to_money(proj_plot["banda_baja_95_lakhs"])
        proj_plot["high_div"] = to_money(proj_plot["banda_alta_95_lakhs"])

        fig_proj = go.Figure()
        fig_proj.add_trace(
            go.Scatter(
                x=pd.concat([proj_plot["anio_proyeccion"], proj_plot["anio_proyeccion"][::-1]]),
                y=pd.concat([proj_plot["high_div"], proj_plot["low_div"][::-1]]),
                fill="toself",
                fillcolor="rgba(19, 124, 115, 0.12)",
                line=dict(color="rgba(19, 124, 115, 0.24)", width=1),
                name="Intervalo 95%",
            )
        )
        fig_proj.add_trace(
            go.Scatter(
                x=proj_plot["anio_proyeccion"],
                y=proj_plot["val_div"],
                mode="lines+markers",
                name=f"Valor Esperado ({currency})",
                line=dict(color="#137C73", width=2.8),
                marker=dict(size=7, color="#137C73"),
            )
        )
        fig_proj.update_layout(
            title=f"Proyección de Valor de Reventa a {sim_horizon} Años ({sim_km_yr:,} km/año)",
            xaxis_title="Años a partir de hoy",
            yaxis_title=f"Valor Proyectado ({currency})",
        )
        render_chart(fig_proj, 365)

    st.markdown("#### ¿Pesa más la Antigüedad o el Kilometraje? (Pearson vs Spearman vs Correlación Parcial)")
    corr_res = compute_correlations_and_partial(d1_df, "depreciation_pct", "age_years", "km_driven")
    cc1, cc2 = st.columns([1.35, 1.0])
    with cc1:
        corr_disp = corr_res["summary_table"].rename(
            columns={
                "Relacion": "Relación Analizada (sobre % Depreciación)",
                "Controlando_Por": "Variable de Control",
                "Pearson_r": "Pearson (r)",
                "Spearman_rho": "Spearman (ρ)",
                "p_value": "p-value",
            }
        ).copy()
        corr_disp["Spearman (ρ)"] = corr_disp["Spearman (ρ)"].map(lambda v: "—" if pd.isna(v) else f"{v:.4f}")
        corr_disp["Pearson (r)"] = corr_disp["Pearson (r)"].map(lambda v: f"{v:.4f}")
        corr_disp["p-value"] = corr_disp["p-value"].map(lambda v: f"{v:.2e}")
        render_clean_table(corr_disp)
    with cc2:
        r_age_pure = abs(corr_res["partial_age_given_km"]["r"])
        r_km_pure = abs(corr_res["partial_km_given_age"]["r"])
        p_km_pure = corr_res["partial_km_given_age"]["p"]
        st.markdown(
            f"""<div class="verdict-pass">
            <b>Hallazgo de Correlación Parcial:</b><br>
            Manteniendo constante el kilometraje, la <b>antigüedad pura</b> conserva una correlación fuerte
            (<code>r = {corr_res['partial_age_given_km']['r']:.3f}</code>, <code>p &lt; 0.0001</code>).
            Manteniendo constante la edad, el efecto aislado del kilometraje baja a
            <code>r = {corr_res['partial_km_given_age']['r']:.3f}</code> (<code>p = {p_km_pure:.4f}</code>).
            <br><b>Conclusión:</b> La edad calendario tiene <b>{r_age_pure/max(r_km_pure,0.01):.1f}× mayor peso lineal</b> que el kilometraje aislado.
            </div>""",
            unsafe_allow_html=True,
        )


# =============================================================================
# MÓDULO 5: LABORATORIO AUTOMÁTICO DE HIPÓTESIS E INFERENCIA
# =============================================================================
elif active_section == "Hipotesis":
    st.subheader("An\u00e1lisis estad\u00edstico")
    st.caption("Contraste de grupos, variables y tendencias.")

    hyp_mode = st.radio(
        "Selecciona el tipo de contraste estadístico:",
        options=[
            "Dos grupos",
            "Contraste Multigrupo + Factorial (ANOVA 1 y 2 Vías / Kruskal-Wallis + Tukey HSD)",
            "Asociación de Variables Categóricas (Chi-Cuadrada χ² + V de Cramér)",
        ],
        horizontal=True,
    )

    if hyp_mode.startswith("Contraste de 2"):
        presets_2g = {
            "¿Existe una 'Prima de Agencia' en el precio (Dealer vs Individual en v3)?": (
                d3_df,
                "seller_type",
                "Dealer",
                "Individual",
                "selling_price_lakhs",
                True,
            ),
            "¿Los autos Automáticos valen significativamente más que los Manuales (v3)?": (
                d3_df,
                "transmission",
                "Automatic",
                "Manual",
                "selling_price_lakhs",
                True,
            ),
            "¿Se deprecian distinto por año los autos Gasolina vs Diésel (car data.csv)?": (
                d1_df,
                "Fuel_Type",
                "Petrol",
                "Diesel",
                "annual_depr_rate_pct",
                False,
            ),
            "¿Cambia la retención de valor (%) entre Agencia vs Particular (car data.csv)?": (
                d1_df,
                "Seller_Type",
                "Dealer",
                "Individual",
                "retention_pct",
                False,
            ),
        }
        q_choice = st.selectbox("Pregunta de investigación / hipótesis de negocio:", list(presets_2g.keys()))
        df_q, g_col, ga, gb, m_col, is_money = presets_2g[q_choice]

        res2 = run_two_group_inference(df_q, g_col, ga, gb, m_col)
        unit_fmt = fmt_money if is_money else (lambda v: f"{v:.2f}%")

        verdict_cls = "verdict-pass" if res2["reject_h0"] else "verdict-warn"
        decision_txt = (
            "SE RECHAZA H₀ — Diferencia Estadísticamente Significativa"
            if res2["reject_h0"]
            else "NO SE RECHAZA H₀ — Sin diferencia estadísticamente significativa"
        )
        st.markdown(
            f"""<div class="{verdict_cls}">
            <b>Veredicto ({res2['chosen_test']}): {decision_txt}</b> (<code>p = {res2['chosen_p']:.4e}</code>)<br>
            <b>Criterio metodológico:</b> {res2['selection_reason']}
            (Shapiro p: <code>{ga}={res2['p_norm_a']:.4f}</code>, <code>{gb}={res2['p_norm_b']:.4f}</code> ·
            Levene p = <code>{res2['p_levene']:.4f}</code>).<br>
            <b>Magnitud práctica:</b> Mediana <b>{ga}</b> = {unit_fmt(res2['median_a'])} vs Mediana <b>{gb}</b> = {unit_fmt(res2['median_b'])} ·
            Tamaño del efecto: <code>d de Cohen = {res2['cohens_d']:.3f}</code>, <code>r biserial = {res2['rank_biserial']:.3f}</code>.
            </div>""",
            unsafe_allow_html=True,
        )

        h_c1, h_c2 = st.columns([1.25, 1.0])
        sub_plot = df_q[df_q[g_col].isin([ga, gb])].copy()
        sub_plot["plot_val"] = to_money(sub_plot[m_col]) if is_money else sub_plot[m_col]

        with h_c1:
            fig_v = px.violin(
                sub_plot,
                x=g_col,
                y="plot_val",
                color=g_col,
                box=True,
                points=False,
                title=f"Distribución Comparada: {ga} vs {gb}",
                labels={g_col: "Grupo", "plot_val": f"Valor ({currency})" if is_money else "Porcentaje (%)"},
                color_discrete_sequence=["#137C73", "#203B57"],
            )
            render_chart(fig_v, 370)

        with h_c2:
            comp_tbl = pd.DataFrame(
                [
                    {"Métrica / Estadístico": f"Muestra {ga} / {gb}", "Resultado": f"n₁ = {res2['n_a']:,} · n₂ = {res2['n_b']:,}"},
                    {"Métrica / Estadístico": f"Media ({ga} vs {gb})", "Resultado": f"{unit_fmt(res2['mean_a'])} vs {unit_fmt(res2['mean_b'])}"},
                    {"Métrica / Estadístico": f"Mediana ({ga} vs {gb})", "Resultado": f"{unit_fmt(res2['median_a'])} vs {unit_fmt(res2['median_b'])}"},
                    {"Métrica / Estadístico": "Prueba Paramétrica (t-test)", "Resultado": f"t = {res2['t_stat']:.3f} (p = {res2['p_ttest']:.4e})"},
                    {"Métrica / Estadístico": "Prueba No Paramétrica (Mann-Whitney)", "Resultado": f"U = {res2['u_stat']:,.0f} (p = {res2['p_mwu']:.4e})"},
                    {"Métrica / Estadístico": "Homocedasticidad (Levene)", "Resultado": f"W = {res2['levene_stat']:.3f} (p = {res2['p_levene']:.4f})"},
                    {"Métrica / Estadístico": "Tamaño del Efecto (d de Cohen)", "Resultado": f"{res2['cohens_d']:.3f}"},
                ]
            )
            render_clean_table(comp_tbl)

    elif hyp_mode.startswith("Contraste Multigrupo"):
        mg_presets = {
            "Tasa de depreciación anual (%) según Combustible (car data.csv)": (d1_df, "Fuel_Type", "Transmission", "annual_depr_rate_pct", False),
            "Precio de reventa según Historial de Dueños (Car details v3)": (d3_df, "owner", "transmission", "selling_price_lakhs", True),
            "Precio de reventa según Tipo de Combustible (Car details v3)": (d3_df, "fuel", "transmission", "selling_price_lakhs", True),
            "Precio de reventa según Gama de Marca (Car details v3)": (d3_df, "brand_tier", "transmission", "selling_price_lakhs", True),
        }
        mg_choice = st.selectbox("Análisis multigrupo y factorial:", list(mg_presets.keys()))
        df_m, factor_a, factor_b, metric_m, is_money_m = mg_presets[mg_choice]

        mg_res = run_multigroup_inference(df_m, factor_a, metric_m)
        anova2_df = run_two_way_anova(df_m, factor_a, factor_b, metric_m)

        st.markdown(
            f"""<div class="{'verdict-pass' if mg_res['reject_h0'] else 'verdict-warn'}">
            <b>Resultado Global ({mg_res['chosen_test']}): {'SE RECHAZA H₀' if mg_res['reject_h0'] else 'NO SE RECHAZA H₀'}</b>
            (Estadístico = <code>{mg_res['chosen_stat']:.3f}</code>, <code>p = {mg_res['chosen_p']:.4e}</code>) ·
            ANOVA F = <code>{mg_res['f_stat']:.2f}</code> (<code>η² = {mg_res['eta_squared']:.3f}</code>) ·
            Kruskal-Wallis H = <code>{mg_res['h_stat']:.2f}</code> (<code>ε² = {mg_res['epsilon_squared']:.3f}</code>).
            </div>""",
            unsafe_allow_html=True,
        )

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown("###### Comparaciones Múltiples Post-Hoc (Tukey HSD)")
            render_clean_table(mg_res["tukey_df"])
            st.markdown(f"###### ANOVA Factorial de Dos Vías (`{factor_a} × {factor_b}`)")
            render_clean_table(anova2_df.round(4))

        with m_col2:
            inter_df = (
                df_m.groupby([factor_a, factor_b])[metric_m]
                .mean()
                .reset_index()
            )
            if is_money_m:
                inter_df[metric_m] = to_money(inter_df[metric_m])
            fig_int = px.line(
                inter_df,
                x=factor_a,
                y=metric_m,
                color=factor_b,
                color_discrete_sequence=MINIMAL_PALETTE,
                markers=True,
                title=f"Interacción Factorial: {factor_a} × {factor_b}",
                labels={metric_m: f"Media ({currency})" if is_money_m else "Media (%)"},
            )
            fig_int.update_traces(line=dict(width=2.6), marker=dict(size=8))
            render_chart(fig_int, 395)

    else:
        chi_pairs = {
            "Tipo de Vendedor × Transmisión (Car details v3)": (d3_df, "seller_type", "transmission"),
            "Tipo de Combustible × Transmisión (Car details v3)": (d3_df, "fuel", "transmission"),
            "Historial de Dueños × Tipo de Vendedor (Car details v3)": (d3_df, "owner", "seller_type"),
            "Combustible × Gama de Marca (Car details v3)": (d3_df, "fuel", "brand_tier"),
        }
        chi_choice = st.selectbox("Par de variables categóricas a contrastar:", list(chi_pairs.keys()))
        df_c, ca, cb = chi_pairs[chi_choice]
        chi_res = run_chi_square_association(df_c, ca, cb)

        st.markdown(
            f"""<div class="{'verdict-pass' if chi_res['reject_h0'] else 'verdict-warn'}">
            <b>Prueba Chi-Cuadrada de Independencia (χ² = {chi_res['chi2']:.2f}, gl = {chi_res['dof']}, p = {chi_res['p_value']:.4e}):</b>
            {'Existe dependencia estadística significativa entre ambas variables.' if chi_res['reject_h0'] else 'Variables estadísticamente independientes.'}
            <br><b>Intensidad de asociación (V de Cramér):</b> <code>V = {chi_res['cramers_v']:.3f}</code> ({chi_res['strength_label']}).
            </div>""",
            unsafe_allow_html=True,
        )

        ch1, ch2 = st.columns([1.2, 1.0])
        ct_pct = pd.crosstab(df_c[ca], df_c[cb], normalize="index") * 100.0
        with ch1:
            fig_hm = px.imshow(
                ct_pct.round(1),
                text_auto=True,
                aspect="auto",
                color_continuous_scale=["#EDF4F3", "#8FBDB6", "#137C73", "#203B57"],
                title=f"Distribución Condicional (% por fila): {ca} → {cb}",
                labels=dict(x=cb, y=ca, color="% Fila"),
            )
            render_chart(fig_hm, 365)
        with ch2:
            st.markdown("###### Tabla de Frecuencias Observadas")
            ct_reset = chi_res["contingency_table"].reset_index()
            render_clean_table(ct_reset)



elif active_section == "Metodos":
    st.subheader("C\u00f3mo se usa la estad\u00edstica")
    st.caption("Gu\u00eda paso a paso de los c\u00e1lculos que hay detr\u00e1s de cada m\u00f3dulo.")

    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            <div class="method-callout">
              <div class="method-kicker">Nivel de significancia</div>
              <b>&alpha; = 0.05</b> en las pruebas de hip\u00f3tesis. Es el umbral de referencia para evaluar evidencia contra la hip\u00f3tesis nula; por s\u00ed solo no mide el tama\u00f1o ni la importancia pr\u00e1ctica de un efecto.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="method-callout-muted">
              <div class="method-kicker">Alfa de Cronbach</div>
              <b>No calculado: no aplica a los datos actuales.</b> No es pertinente para las variables de veh\u00edculos. El apartado Encuesta lo calcula por dimensi\u00f3n cuando se cargan respuestas. En la f\u00f3rmula, k es el n\u00famero de reactivos.<br><code>&alpha;<sub>C</sub> = [k/(k&minus;1)] &middot; [1 &minus; (&sum;&sigma;<sub>i</sub><sup>2</sup> / &sigma;<sub>T</sub><sup>2</sup>)]</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Recorrido por los m\u00f3dulos")
    with st.expander("1. Datos: limpieza y diagn\u00f3stico", expanded=True):
        st.markdown(
            """
            1. Elimina duplicados, identifica motocicletas y estandariza unidades y valores inv\u00e1lidos.
            2. En el cat\u00e1logo v3, imputa datos mec\u00e1nicos faltantes con la mediana por combustible y transmisi\u00f3n; si falta ese grupo, usa la mediana general.
            3. Construye variables derivadas como antig\u00fcedad, logaritmo de precio, retenci\u00f3n y depreciaci\u00f3n.
            4. Resume la distribuci\u00f3n y explora extremos con histogramas, diagramas de caja y Q-Q.

            **M\u00e9todos:** media, mediana, desviaci\u00f3n est\u00e1ndar, IC del 95%, IQR, asimetr\u00eda, curtosis, Shapiro-Wilk, D'Agostino K\u00b2, criterio de Tukey (1.5\u00d7IQR) y Z-score (&plusmn;3).
            """
        )

    with st.expander("2. Tasador: estimaci\u00f3n y validaci\u00f3n", expanded=False):
        st.markdown(
            """
            1. Usa las caracter\u00edsticas del veh\u00edculo y modela el precio en escala logar\u00edtmica.
            2. Ajusta una regresi\u00f3n OLS y corrige la vuelta a la escala de precio con el factor de Duan.
            3. Compara OLS, Ridge, Lasso, Random Forest e HistGradientBoosting con validaci\u00f3n cruzada de 5 particiones.
            4. Para una valuaci\u00f3n individual, combina OLS (40%), Random Forest (30%) y Boosting (30%); presenta intervalos de confianza y predicci\u00f3n al 95%.

            **M\u00e9todos:** regresi\u00f3n lineal m\u00faltiple, regularizaci\u00f3n L1/L2, ensambles, R\u00b2, RMSE, MAE, intervalos al 95%, p-valores, factor de inflaci\u00f3n de varianza (VIF) y contribuciones multiplicativas.
            """
        )

    with st.expander("3. Mercado: detecci\u00f3n de oportunidades", expanded=False):
        st.markdown(
            """
            1. Estima un precio de referencia para cada auto del cat\u00e1logo.
            2. En el cat\u00e1logo combina OLS (45%) y HistGradientBoosting (55%); compara la referencia con el precio publicado y calcula ahorro o sobreprecio.
            3. Usa residuales estudentizados y distancia de Cook para se\u00f1alar observaciones influyentes que requieren revisi\u00f3n.
            4. Ordena y filtra los resultados para facilitar la b\u00fasqueda de oportunidades.

            **M\u00e9todos:** modelo econom\u00e9trico y de boosting, residuales estudentizados, distancia de Cook y reglas de clasificaci\u00f3n por desviaci\u00f3n respecto al precio estimado. Las alertas son indicadores para revisar el anuncio, no una confirmaci\u00f3n de fraude o error.
            """
        )

    with st.expander("4. Depreciaci\u00f3n: curvas, proyecciones y correlaciones", expanded=False):
        st.markdown(
            """
            1. Calcula la retenci\u00f3n del valor respecto al precio nuevo.
            2. Ajusta una curva exponencial y deriva la tasa anual y la p\u00e9rdida marginal.
            3. Estima escenarios de reventa con edad, kilometraje, combustible y transmisi\u00f3n; muestra una banda aproximada al 95% bajo el modelo.
            4. Contrasta correlaciones simples con correlaciones parciales que controlan la otra variable.

            **M\u00e9todos:** regresi\u00f3n exponencial no lineal, regresi\u00f3n log-lineal, intervalos proyectados, correlaci\u00f3n de Pearson, rho de Spearman y correlaci\u00f3n parcial. El punto de compra sugerido combina p\u00e9rdida marginal estimada e \u00edndice modelado de desgaste.
            """
        )

    with st.expander("5. An\u00e1lisis estad\u00edstico: contraste de hip\u00f3tesis", expanded=False):
        st.markdown(
            """
            1. Selecciona dos grupos, varios grupos o dos variables categ\u00f3ricas.
            2. Revisa normalidad con Shapiro-Wilk y homogeneidad de varianzas con Levene cuando corresponde.
            3. Elige o compara pruebas param\u00e9tricas y no param\u00e9tricas seg\u00fan el contraste.
            4. Interpreta el p-valor junto con el tama\u00f1o del efecto y el contexto del problema.

            **M\u00e9todos:** t de Student/Welch, U de Mann-Whitney, ANOVA de una y dos v\u00edas (con interacci\u00f3n cuando hay datos en todas las celdas), Kruskal-Wallis, Tukey HSD, chi-cuadrada y V de Cram\u00e9r; d de Cohen, correlaci\u00f3n biserial de rangos, eta cuadrada y epsilon cuadrada.
            """
        )

    st.markdown("#### Aclaraci\u00f3n sobre los dos alfa")
    st.markdown(
        "**Alfa de significancia (&alpha; = 0.05)** es el umbral usado en las pruebas inferenciales. "
        "**Alfa de Cronbach** es un coeficiente de consistencia interna para escalas con varios reactivos. "
        "Comparten el nombre, pero miden cosas distintas; el segundo se calcula en Encuesta al cargar respuestas del cuestionario."
    )

elif active_section == "Encuesta":
    st.subheader("Cuestionario de evaluaci\u00f3n")
    st.caption("Instrumento piloto para evaluar la experiencia de uso, la utilidad y la comprensi\u00f3n del sistema.")
    st.warning("Es una propuesta creada para esta aplicaci\u00f3n; antes de usarla como instrumento formal, realiza una prueba piloto y revisa que las preguntas representen cada dimensi\u00f3n.")

    st.markdown(
        "Responde despu\u00e9s de explorar **Datos, Tasador, Mercado, Depreciaci\u00f3n y An\u00e1lisis estad\u00edstico**. "
        "Usa la misma escala en todas las preguntas: **1 = totalmente en desacuerdo** y **5 = totalmente de acuerdo**. "
        "Cada grupo mide una dimensi\u00f3n distinta; el alfa se calcula por separado para cada grupo."
    )
    for scale_name, items in SURVEY_SCALES.items():
        with st.expander(f"{scale_name} ({len(items)} preguntas)", expanded=True):
            for item_code, question in items:
                st.markdown(f"- **{item_code}** | {question}")

    template_columns = ["respuesta_id"] + [code for items in SURVEY_SCALES.values() for code, _ in items]
    template_csv = pd.DataFrame(columns=template_columns).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Descargar plantilla CSV",
        data=template_csv,
        file_name="cuestionario_autovaluador.csv",
        mime="text/csv",
        key="survey_template_download",
    )
    st.caption("La plantilla no solicita datos personales. En Google Forms, usa los codigos como encabezados o renombra las columnas del CSV exportado antes de cargarlo.")

    uploaded_survey = st.file_uploader("Cargar respuestas en CSV", type=["csv"], key="survey_responses_upload")
    if uploaded_survey is not None:
        try:
            survey_df = pd.read_csv(uploaded_survey)
        except Exception as exc:
            st.error(f"No se pudo leer el CSV: {exc}")
        else:
            required_items = [code for items in SURVEY_SCALES.values() for code, _ in items]
            missing_columns = [column for column in required_items if column not in survey_df.columns]
            if missing_columns:
                st.error("Faltan columnas requeridas: " + ", ".join(missing_columns))
            elif survey_df.empty:
                st.info("La plantilla aun no tiene respuestas.")
            else:
                st.markdown("#### Resultados de consistencia interna")
                scale_results = []
                detail_results = []
                for scale_name, items in SURVEY_SCALES.items():
                    item_codes = [code for code, _ in items]
                    result = analyze_cronbach_scale(survey_df[item_codes])
                    scale_results.append((scale_name, result))
                    detail = result["diagnostics"].copy()
                    detail.insert(0, "Escala", scale_name)
                    detail_results.append(detail)

                metric_cols = st.columns(len(scale_results))
                for col, (scale_name, result) in zip(metric_cols, scale_results):
                    alpha_value = result["alpha"]
                    with col:
                        st.metric(
                            scale_name,
                            f"{alpha_value:.3f}" if alpha_value is not None else "Sin resultado",
                            f"{result['complete_n']} respuestas completas",
                            help="Alfa de Cronbach calculado solo con casos completos de esta escala.",
                        )

                invalid_total = sum(result["invalid_n"] for _, result in scale_results)
                incomplete_total = sum(result["incomplete_n"] for _, result in scale_results)
                if invalid_total:
                    st.warning(f"Se detectaron respuestas no numericas o fuera del rango 1 a 5 en {invalid_total} casos de escala; se excluyeron del calculo.")
                if incomplete_total:
                    st.caption(f"Se omitieron {incomplete_total} casos incompletos por escala.")

                st.markdown("##### Diagnostico por pregunta")
                diagnostic_df = pd.concat(detail_results, ignore_index=True)
                diagnostic_df["Correlaci\u00f3n con resto de la escala"] = diagnostic_df["Correlaci\u00f3n con resto de la escala"].map(
                    lambda value: "-" if pd.isna(value) else f"{value:.3f}"
                )
                diagnostic_df["Alfa si se retira"] = diagnostic_df["Alfa si se retira"].map(
                    lambda value: "-" if pd.isna(value) else f"{value:.3f}"
                )
                render_clean_table(diagnostic_df)
                st.caption("Interpreta estos indicadores como apoyo, no como una regla automatica para borrar preguntas. El alfa no demuestra por si solo que la escala tenga una sola dimension.")
