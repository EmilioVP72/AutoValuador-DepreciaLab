from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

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
    page_title="AutoValuador & DepreciaLab IQ | Inteligencia de Datos",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta editorial minimalista en tonos claros y legibles
MINIMAL_PALETTE = ["#765744", "#B08A68", "#39423D", "#A9A39A", "#B36B52", "#6F7D75"]

# =============================================================================
# ESTILO EDITORIAL C?LIDO
# =============================================================================
st.markdown(
    """
    <style>
    :root { --ink:#24211E; --muted:#77716A; --paper:#F5F2EC; --surface:#FFFEFC; --line:#E6E0D7; --coffee:#765744; --coffee-dark:#49372B; }
    .stApp { background:#F5F2EC; color:#24211E; }
    section[data-testid="stSidebar"] { background:#EEE9E1; border-right:1px solid #DED6CB; }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label *,
    section[data-testid="stSidebar"] [data-testid="stToggle"] label,
    section[data-testid="stSidebar"] [data-testid="stToggle"] label *,
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"],
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"] *,
    section[data-testid="stSidebar"] [data-testid="stMetricValue"],
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] *,
    section[data-testid="stSidebar"] [data-testid="stMetricDelta"],
    section[data-testid="stSidebar"] [data-testid="stMetricDelta"] *,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color:#302923 !important;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] summary,
    section[data-testid="stSidebar"] small,
    section[data-testid="stSidebar"] [data-baseweb="select"] span {
        color:#302923 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#6F685F !important; }
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] [data-baseweb="select"] * { color:#302923 !important; }
    .block-container { padding-top:2rem; padding-bottom:3rem; max-width:1450px; }
    .hero-box { background:linear-gradient(120deg,#302923 0%,#49372B 65%,#654B39 100%); border:1px solid #5B493D; border-radius:20px; padding:2rem 2.2rem; margin-bottom:1.2rem; box-shadow:0 14px 34px rgba(48,41,35,.12); }
    .hero-title { font-size:clamp(1.7rem,3vw,2.35rem); font-weight:650; color:#FBF8F2; margin:0 0 .3rem; letter-spacing:-.04em; }
    .hero-sub { font-size:.96rem; color:#E2D8CC; margin:0; line-height:1.65; max-width:900px; }
    .method-pill { display:inline-block; background:rgba(255,255,255,.08); color:#F2EAE0; border:1px solid rgba(255,255,255,.18); border-radius:999px; padding:.24rem .72rem; font-size:.72rem; margin:.7rem .35rem 0 0; }
    .kpi-card { background:#FFFEFC; border:1px solid #E6E0D7; border-radius:15px; padding:1.05rem 1.15rem; box-shadow:0 5px 16px rgba(54,45,36,.035); height:100%; }
    .kpi-label { font-size:.70rem; font-weight:600; text-transform:uppercase; letter-spacing:.08em; color:#827A71; margin-bottom:.25rem; }
    .kpi-value { font-size:1.42rem; font-weight:650; color:#302923; margin-bottom:.18rem; letter-spacing:-.025em; }
    .kpi-delta { font-size:.78rem; color:#77716A; }
    .verdict-pass,.verdict-warn,.verdict-danger { border-radius:12px; padding:.9rem 1.1rem; margin:.65rem 0; font-size:.92rem; line-height:1.55; }
    .verdict-pass { background:#EEF2EC; border:1px solid #DCE4D9; border-left:3px solid #66746A; color:#344338; }
    .verdict-warn { background:#F1ECE4; border:1px solid #E5DACC; border-left:3px solid #A57B55; color:#49372B; }
    .verdict-danger { background:#F7ECE8; border:1px solid #EBD8D0; border-left:3px solid #B36B52; color:#653F33; }
    .verdict-pass code,.verdict-warn code,.verdict-danger code { background:rgba(73,55,43,.08); color:#302923; padding:.1rem .35rem; border-radius:4px; font-size:.84rem; }
    h1,h2,h3,h4 { color:#302923 !important; letter-spacing:-.025em; }
    [data-testid="stCaptionContainer"] { color:#77716A; }
    [data-testid="stVerticalBlockBorderWrapper"] { border-color:#E6E0D7 !important; border-radius:16px !important; background:#FFFEFC; }
    div[data-testid="stSelectbox"]>div,div[data-testid="stNumberInput"]>div,div[data-testid="stTextInput"]>div { border-radius:10px; }
    .stButton>button,[data-testid="stDownloadButton"] button { border-radius:10px; }
    div[data-testid="stDataFrame"] { border:1px solid #E6E0D7; border-radius:13px; overflow:hidden; background:#FFFEFC; }
    .minimal-table-wrap { border:1px solid #E6E0D7; border-radius:13px; overflow-x:auto; background:#FFFEFC; margin:.4rem 0 .9rem; }
    table.minimal-table { width:100%; border-collapse:collapse; font-size:.86rem; color:#39342F; background:#FFFEFC; }
    table.minimal-table thead tr { background:#F0ECE5; border-bottom:1px solid #E6E0D7; }
    table.minimal-table th { text-align:left; padding:.62rem .85rem; font-weight:600; font-size:.76rem; text-transform:uppercase; letter-spacing:.04em; color:#77716A; white-space:nowrap; }
    table.minimal-table td { padding:.58rem .85rem; border-bottom:1px solid #F0ECE5; color:#302923; }
    table.minimal-table tbody tr:last-child td { border-bottom:none; }
    table.minimal-table tbody tr:hover { background:#F7F4EF; }
    @media(max-width:700px) { .block-container{padding-left:1rem;padding-right:1rem}.hero-box{padding:1.4rem;border-radius:15px} }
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
    """Aplica el tema c?lido editorial a las gr?ficas y mejora la exploraci?n visual."""
    fig.update_layout(
        template="simple_white", height=height, paper_bgcolor="#FFFEFC", plot_bgcolor="#FFFEFC",
        margin=dict(l=28, r=24, t=118, b=52),
        font=dict(family="Inter, system-ui, -apple-system, sans-serif", color="#514A43", size=12),
        title=dict(font=dict(color="#302923", size=14), x=0.02, y=0.97, xanchor="left", yanchor="top"),
        colorway=MINIMAL_PALETTE,
        legend=dict(orientation="h", yanchor="bottom", y=1.18, xanchor="left", x=0.02,
                    entrywidth=0.30, entrywidthmode="fraction", bgcolor="rgba(255,254,252,.92)",
                    font=dict(color="#514A43", size=10)),
        hoverlabel=dict(bgcolor="#302923", bordercolor="#302923", font=dict(color="#FFFEFC", size=12)),
        hovermode="closest", dragmode="zoom",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EEE9E1", linecolor="#DDD5CB", zerolinecolor="#DED6CB",
                     tickfont=dict(color="#77716A"), title_font=dict(color="#514A43"),
                     showspikes=True, spikethickness=1, spikecolor="#B08A68")
    fig.update_yaxes(showgrid=True, gridcolor="#EEE9E1", linecolor="#DDD5CB", zerolinecolor="#DED6CB",
                     tickfont=dict(color="#77716A"), title_font=dict(color="#514A43"),
                     showspikes=True, spikethickness=1, spikecolor="#B08A68")
    return fig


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


def render_chart(fig: go.Figure, height: int = 395) -> None:
    st.plotly_chart(
        style_fig(fig, height), width="stretch", theme=None,
        config={"displaylogo": False, "displayModeBar": True, "scrollZoom": True,
                "modeBarButtonsToAdd": ["select2d", "lasso2d", "drawline", "drawopenpath", "eraseshape", "resetScale2d"],
                "toImageButtonOptions": {"format": "png", "filename": "autovalor-grafica", "scale": 2}},
    )


def render_clean_table(df: pd.DataFrame, max_height: int | None = None) -> None:
    """Renderiza tablas resumen con estética clara minimalista garantizada."""
    if max_height is not None and len(df) > 12:
        styled = df.style.set_properties(
            **{
                "background-color": "#FFFEFC",
                "color": "#302923",
                "border-color": "#E6E0D7",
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
    st.caption("INTELIGENCIA DE MERCADO AUTOMOTRIZ")
    active_section = st.radio(
        "Secciones",
        ["Datos", "Tasador", "Oportunidades", "Depreciacion", "Hipotesis"],
        format_func=lambda section: {
            "Datos": "01  |  Calidad de datos",
            "Tasador": "02  |  Tasador inteligente",
            "Oportunidades": "03  |  Oportunidades",
            "Depreciacion": "04  |  Depreciacion",
            "Hipotesis": "05  |  Laboratorio de hipotesis",
        }[section],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("#### Preferencias")
    st.markdown("#### Divisa")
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
    st.markdown("#### Preparacion de datos")
    exclude_motos = st.toggle(
        "Aislar automóviles en car data.csv",
        value=True,
        help="Filtra las motocicletas infiltradas en car data.csv (Royal Enfield, KTM, Bajaj, Yamaha, etc.) para no sesgar las curvas de depreciación automotriz.",
    )
    deduplicate_v3 = st.toggle(
        "Eliminar duplicados en v3",
        value=True,
        help="Remueve 1,202 registros idénticos re-publicados por agencias para evitar sobreajuste.",
    )

    with st.spinner("Actualizando modelos estadísticos..."):
        d1_df, d3_df, audit = cached_datasets(exclude_motos, deduplicate_v3)
        val_suite = cached_valuation_suite(exclude_motos, deduplicate_v3)
        dep_suite = cached_depreciation_suite(exclude_motos, deduplicate_v3)

    st.markdown("---")
    st.markdown("#### Muestra activa")
    st.caption("Dataset: `vehicle-dataset-from-cardekho`")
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
}
section_descriptions = {
    "Datos": "Conoce la muestra, revisa su calidad y explora la distribucion del mercado.",
    "Tasador": "Estima el valor de un vehiculo con modelos estadisticos y de aprendizaje automatico.",
    "Oportunidades": "Encuentra vehiculos cuyo precio se aleja de la referencia estimada.",
    "Depreciacion": "Compara la evolucion del valor y simula escenarios de reventa.",
    "Hipotesis": "Contrasta preguntas de negocio con pruebas estadisticas adecuadas.",
}
st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">{section_titles[active_section]}</div>
        <p class="hero-sub">{section_descriptions[active_section]}</p>
        <div><span class="method-pill">AutoValuador / DepreciaLab</span>
        <span class="method-pill">Analisis de datos automotriz</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# MÓDULO 1: CALIDAD DE DATOS Y EDA ESTADÍSTICO
# =============================================================================
if active_section == "Datos":
    st.subheader("Auditoría de Higiene de Datos y Diagnóstico Distribucional")
    st.caption(
        "Revisión previa al modelado sobre anomalías reales del repositorio: registros duplicados, "
        "unidades mixtas (`km/kg` vs `kmpl`, `kgm` vs `Nm`), nulos disfrazados (`0.0 kmpl`, `' bhp'`) y motocicletas mezcladas con autos."
    )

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
            color_discrete_sequence=["#765744"],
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
            color_discrete_sequence=["#66746A"],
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
                marker=dict(color="#765744", size=5, opacity=0.6),
            )
        )
        line_x = np.array([np.min(osm), np.max(osm)])
        fig_qq.add_trace(
            go.Scatter(
                x=line_x,
                y=slope * line_x + intercept,
                mode="lines",
                name=f"Ajuste Normal (R={r_qq:.3f})",
                line=dict(color="#B36B52", width=2, dash="dash"),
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
            color_discrete_sequence=["#77716A"],
        )
        fig_out.add_hline(
            y=float(up_tukey),
            line_dash="dot",
            line_color="#B08A68",
            annotation_text="Tukey Q3 + 1.5×IQR",
            annotation_font_color="#765744",
        )
        fig_out.add_hline(
            y=float(up_z3),
            line_dash="dash",
            line_color="#B36B52",
            annotation_text="Z-Score (+3σ)",
            annotation_font_color="#653F33",
        )
        render_chart(fig_out, 365)


# =============================================================================
# MÓDULO 2: TASADOR INTELIGENTE (OLS + ALGORITMOS ML)
# =============================================================================
elif active_section == "Tasador":
    st.subheader("Tasador Estadístico con Intervalos de Confianza y Consenso ML")
    st.caption(
        "Integra regresión econométrica **OLS log-lineal con corrección de Duan** (intervalos al 95%) "
        "y ensambles no lineales (**Random Forest** y **HistGradientBoosting**) validados por validación cruzada de 5 pliegues."
    )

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
            color_discrete_map={"Aporta Valor": "#66746A", "Resta Valor": "#B36B52"},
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
            color_discrete_sequence=["#765744"],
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
    st.subheader("Escáner de Oportunidades y Auditoría de Residuales / Distancia de Cook")
    st.caption(
        "Contrasta el precio publicado contra su valor justo esperado empleando **Residuales Estudentizados** "
        "y **Distancia de Cook ($D_i > 4/n$)** para distinguir gangas reales frente a sobreprecios o anomalías."
    )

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
        "Ganga Estadística (Subvaluado)": "#66746A",
        "Precio Justo de Mercado": "#A9A39A",
        "Sobreprecio (Sobrevaluado)": "#B08A68",
        "Anomalía / Revisión Mecánica": "#B36B52",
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
                    line=dict(color="#514A43", dash="dash", width=1.4),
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
                line_color="#B36B52",
                annotation_text="Umbral 4/n",
                annotation_font_color="#653F33",
            )
            fig_cook.add_vline(x=-0.85, line_dash="dash", line_color="#66746A")
            fig_cook.add_vline(x=0.85, line_dash="dash", line_color="#B08A68")
            render_chart(fig_cook, 400)

    st.markdown("#### Mejores Oportunidades Detectadas (Ordenadas por Ahorro)")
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
    st.subheader("DepreciaLab — Curvas Actuariales de Retención y Punto Óptimo de Compra")
    st.caption(
        "Modela la relación exacta `Present_Price` vs `Selling_Price` de `car data.csv` mediante **regresión exponencial** "
        "$V(t) = V_0 \\cdot \\alpha e^{-\\lambda t}$, análisis marginal y **correlación parcial**."
    )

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
                marker=dict(color="#A9A39A", size=6.5, opacity=0.6),
            )
        )
        fig_dep.add_trace(
            go.Scatter(
                x=curve_df["age_years"],
                y=curve_df["retention_pct"],
                mode="lines",
                name="Curva Exponencial V(t)/V₀",
                line=dict(color="#765744", width=2.8),
            )
        )
        fig_dep.add_trace(
            go.Scatter(
                x=curve_df["age_years"],
                y=curve_df["marginal_annual_drop_pct"],
                mode="lines",
                name="Pérdida Marginal Anual |dV/dt| (%)",
                line=dict(color="#B08A68", width=2, dash="dot"),
            )
        )
        sweet_x = dep_suite["sweet_spot_age"]
        fig_dep.add_vrect(
            x0=max(sweet_x - 0.8, 0.5),
            x1=sweet_x + 0.8,
            fillcolor="#66746A",
            opacity=0.10,
            line_width=0,
            annotation_text=f"Zona Óptima ({sweet_x:.1f} años)",
            annotation_position="top right",
            annotation_font_color="#66746A",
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
    st.markdown("#### Proyector Personalizado de Reventa Futura (Intervalo 95%)")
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
                fillcolor="rgba(37, 99, 235, 0.10)",
                line=dict(color="rgba(37, 99, 235, 0.22)", width=1),
                name="Intervalo 95%",
            )
        )
        fig_proj.add_trace(
            go.Scatter(
                x=proj_plot["anio_proyeccion"],
                y=proj_plot["val_div"],
                mode="lines+markers",
                name=f"Valor Esperado ({currency})",
                line=dict(color="#765744", width=2.8),
                marker=dict(size=7, color="#765744"),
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
    st.subheader("Laboratorio Automático de Pruebas de Hipótesis e Inferencia")
    st.caption(
        "Verifica automáticamente los supuestos de **Normalidad (Shapiro-Wilk)** y **Homocedasticidad (Levene)** "
        "para seleccionar entre pruebas paramétricas y no paramétricas ($\\alpha = 0.05$)."
    )

    hyp_mode = st.radio(
        "Selecciona el tipo de contraste estadístico:",
        options=[
            "Contraste de 2 Grupos (t-Student / Welch vs Mann-Whitney U)",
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
                color_discrete_sequence=["#765744", "#66746A"],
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
                color_continuous_scale="Blues",
                title=f"Distribución Condicional (% por fila): {ca} → {cb}",
                labels=dict(x=cb, y=ca, color="% Fila"),
            )
            render_chart(fig_hm, 365)
        with ch2:
            st.markdown("###### Tabla de Frecuencias Observadas")
            ct_reset = chi_res["contingency_table"].reset_index()
            render_clean_table(ct_reset)
