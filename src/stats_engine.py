from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import optimize, stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =============================================================================
# 1. ESTADÍSTICA DESCRIPTIVA AVANZADA Y DIAGNÓSTICO DE DISTRIBUCIÓN
# =============================================================================
def compute_distribution_stats(series: pd.Series, name: str = "Variable") -> dict:
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(clean)
    if n < 3:
        return {"variable": name, "n": n}

    mean = float(np.mean(clean))
    sd = float(np.std(clean, ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_low, ci_high = mean - t_crit * se, mean + t_crit * se

    q25, median, q75 = np.percentile(clean, [25, 50, 75])
    iqr = float(q75 - q25)
    skew = float(stats.skew(clean, bias=False))
    kurt = float(stats.kurtosis(clean, fisher=True, bias=False))
    cv_pct = float((sd / abs(mean)) * 100.0) if mean != 0 else np.nan

    # Prueba de normalidad: Shapiro-Wilk (muestra <= 5000) + D'Agostino K²
    sample_shapiro = clean if n <= 5000 else np.random.default_rng(42).choice(clean, size=5000, replace=False)
    shapiro_stat, shapiro_p = stats.shapiro(sample_shapiro)
    dagostino_stat, dagostino_p = stats.normaltest(clean) if n >= 20 else (np.nan, np.nan)

    return {
        "variable": name,
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "median": float(median),
        "iqr": iqr,
        "min": float(np.min(clean)),
        "max": float(np.max(clean)),
        "skewness": skew,
        "kurtosis": kurt,
        "cv_pct": cv_pct,
        "shapiro_w": float(shapiro_stat),
        "shapiro_p": float(shapiro_p),
        "dagostino_k2": float(dagostino_stat) if not np.isnan(dagostino_stat) else None,
        "dagostino_p": float(dagostino_p) if not np.isnan(dagostino_p) else None,
        "is_normal_005": bool(shapiro_p >= 0.05),
    }


# =============================================================================
# 2. MOTOR DE TASACIÓN OLS EXPLICABLE + ALGORITMOS ML + CAZA-GANGAS (APP 1)
# =============================================================================
@dataclass
class ValuationArtifacts:
    ols_result: sm.regression.linear_model.RegressionResultsWrapper
    feature_columns: list[str]
    smearing_factor: float
    coef_table: pd.DataFrame
    vif_table: pd.DataFrame
    model_metrics: dict
    cv_comparison_df: pd.DataFrame
    ml_pipeline_rf: Pipeline
    ml_pipeline_gb: Pipeline
    scored_catalog: pd.DataFrame


def _build_ols_design_matrix(df: pd.DataFrame, reference_columns: list[str] | None = None) -> pd.DataFrame:
    """Construye la matriz X numérica float64 para OLS sobre log(selling_price_lakhs)."""
    X = pd.DataFrame(index=df.index)
    X["age_years"] = df["age_years"].astype(float)
    X["log_km"] = np.log1p(df["km_driven"].astype(float))
    X["max_power_bhp"] = df["max_power_bhp"].astype(float)
    X["engine_cc_100"] = df["engine_cc"].astype(float) / 100.0
    X["mileage_kmpl"] = df["mileage_kmpl"].astype(float)
    X["owner_rank"] = df["owner_rank"].astype(float)

    # Indicadores categóricos interpretables con categoría base clara:
    # Base: Combustible = Petrol, Transmisión = Manual, Vendedor = Individual, Gama = Volumen / Económico
    X["fuel_Diesel"] = (df["fuel"] == "Diesel").fillna(False).astype(float)
    X["fuel_Alt_CNG_LPG"] = df["fuel"].isin(["CNG", "LPG"]).fillna(False).astype(float)
    X["trans_Automatic"] = (df["transmission"] == "Automatic").fillna(False).astype(float)
    X["seller_Dealer"] = (df["seller_type"] == "Dealer").fillna(False).astype(float)
    X["seller_Trustmark"] = (df["seller_type"] == "Trustmark Dealer").fillna(False).astype(float)
    X["tier_Media"] = (df["brand_tier"] == "Gama Media").fillna(False).astype(float)
    X["tier_Premium"] = (df["brand_tier"] == "Premium / Lujo").fillna(False).astype(float)

    X = sm.add_constant(X, has_constant="add")
    if reference_columns is not None:
        for col in reference_columns:
            if col not in X.columns:
                X[col] = 0.0
        X = X[reference_columns]
    return X.astype(float)


FRIENDLY_LABELS = {
    "const": "Intercepto Base (Auto Nuevo Gasolina/Manual/Particular)",
    "age_years": "Antigüedad (por cada año adicional)",
    "log_km": "Uso acumulado ln(Km + 1)",
    "max_power_bhp": "Potencia Máxima (por cada +1 BHP)",
    "engine_cc_100": "Cilindrada (por cada +100 CC)",
    "mileage_kmpl": "Rendimiento (por cada +1 km/l)",
    "owner_rank": "Historial de Dueños (por dueño adicional)",
    "fuel_Diesel": "Motor Diésel (vs Gasolina)",
    "fuel_Alt_CNG_LPG": "Combustible Alterno GNC/GLP (vs Gasolina)",
    "trans_Automatic": "Transmisión Automática (vs Manual)",
    "seller_Dealer": "Vendedor Agencia / Dealer (vs Particular)",
    "seller_Trustmark": "Agencia Certificada Trustmark (vs Particular)",
    "tier_Media": "Marca Gama Media (vs Económico)",
    "tier_Premium": "Marca Premium / Lujo (vs Económico)",
}


def train_valuation_suite(market_df: pd.DataFrame) -> ValuationArtifacts:
    df = market_df.reset_index(drop=True).copy()
    y_log = df["log_selling_price"].astype(float)
    X_ols = _build_ols_design_matrix(df)
    feature_cols = list(X_ols.columns)

    ols_model = sm.OLS(y_log, X_ols)
    ols_res = ols_model.fit()

    # Factor de corrección de Duan para destransformar ln(Precio) sin sesgo
    residuals = ols_res.resid.to_numpy(dtype=float)
    smearing = float(np.mean(np.exp(residuals)))

    # Tabla econométrica de coeficientes
    ci = ols_res.conf_int(alpha=0.05)
    coef_rows = []
    for var in feature_cols:
        beta = float(ols_res.params[var])
        pct_impact = (np.exp(beta) - 1.0) * 100.0 if var != "const" else np.nan
        coef_rows.append(
            {
                "variable": var,
                "descripcion": FRIENDLY_LABELS.get(var, var),
                "coef_log": beta,
                "impacto_pct": pct_impact,
                "std_err": float(ols_res.bse[var]),
                "t_stat": float(ols_res.tvalues[var]),
                "p_value": float(ols_res.pvalues[var]),
                "ci95_low": float(ci.loc[var, 0]),
                "ci95_high": float(ci.loc[var, 1]),
                "significativo": bool(ols_res.pvalues[var] < 0.05),
            }
        )
    coef_table = pd.DataFrame(coef_rows)

    # Tabla de Factor de Inflación de la Varianza (VIF)
    X_no_const = X_ols.drop(columns=["const"])
    vif_rows = []
    X_np = X_no_const.to_numpy(dtype=float)
    for idx, col in enumerate(X_no_const.columns):
        vif_val = float(variance_inflation_factor(X_np, idx))
        if vif_val < 5.0:
            diag = "Óptimo (Sin multicolinealidad severa)"
        elif vif_val < 10.0:
            diag = "Moderado (Vigilar correlación)"
        else:
            diag = "Alto (Multicolinealidad fuerte)"
        vif_rows.append(
            {
                "variable": FRIENDLY_LABELS.get(col, col),
                "codigo": col,
                "vif": vif_val,
                "diagnostico": diag,
            }
        )
    vif_table = pd.DataFrame(vif_rows).sort_values("vif", ascending=False).reset_index(drop=True)

    # =========================================================================
    # Benchmark con Validación Cruzada 5-Fold: OLS vs Ridge vs Lasso vs RF vs HGB
    # =========================================================================
    num_features = ["age_years", "log_km", "max_power_bhp", "engine_cc", "mileage_kmpl", "owner_rank"]
    cat_features = ["fuel", "transmission", "seller_type", "brand_tier", "brand"]

    pre_linear = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
        ]
    )
    pre_tree = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
        ]
    )

    candidate_models = {
        "OLS Lineal Múltiple": Pipeline([("pre", pre_linear), ("reg", LinearRegression())]),
        "Ridge (Regularización L2)": Pipeline([("pre", pre_linear), ("reg", Ridge(alpha=5.0))]),
        "Lasso (Regularización L1)": Pipeline([("pre", pre_linear), ("reg", Lasso(alpha=0.002, max_iter=5000))]),
        "Random Forest (Ensamble)": Pipeline(
            [("pre", pre_tree), ("reg", RandomForestRegressor(n_estimators=140, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1))]
        ),
        "HistGradientBoosting": Pipeline(
            [("pre", pre_tree), ("reg", HistGradientBoostingRegressor(max_iter=200, max_depth=8, learning_rate=0.07, random_state=42))]
        ),
    }

    X_ml = df[num_features + cat_features].copy()
    for c in cat_features:
        X_ml[c] = X_ml[c].astype(str)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_records = []

    for model_name, pipe in candidate_models.items():
        scores = cross_validate(
            pipe,
            X_ml,
            y_log,
            cv=kf,
            scoring=("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"),
            n_jobs=-1,
        )
        mean_mae_log = float(-np.mean(scores["test_neg_mean_absolute_error"]))
        approx_mape_pct = (np.exp(mean_mae_log) - 1.0) * 100.0
        cv_records.append(
            {
                "Algoritmo": model_name,
                "R2_CV_Promedio": float(np.mean(scores["test_r2"])),
                "R2_CV_SD": float(np.std(scores["test_r2"])),
                "RMSE_Log": float(-np.mean(scores["test_neg_root_mean_squared_error"])),
                "MAE_Log": mean_mae_log,
                "Error_Relativo_Mediano_Pct": float(approx_mape_pct),
            }
        )

    cv_comparison_df = pd.DataFrame(cv_records).sort_values("R2_CV_Promedio", ascending=False).reset_index(drop=True)

    # Entrenar modelos finales ML para inferencia híbrida en vivo
    rf_pipe = candidate_models["Random Forest (Ensamble)"].fit(X_ml, y_log)
    gb_pipe = candidate_models["HistGradientBoosting"].fit(X_ml, y_log)

    # =========================================================================
    # Escáner Caza-Gangas: Residuales Estudentizados + Distancia de Cook
    # =========================================================================
    influence = OLSInfluence(ols_res)
    stud_resid = np.asarray(influence.resid_studentized_internal, dtype=float)
    cooks_d = np.asarray(influence.cooks_distance[0], dtype=float)

    ols_pred_lakhs = np.exp(ols_res.fittedvalues.to_numpy(dtype=float)) * smearing
    gb_pred_lakhs = np.exp(gb_pipe.predict(X_ml))
    # Valor justo híbrido (combina estructura econométrica + ajuste local por marca/modelo)
    fair_price_lakhs = 0.45 * ols_pred_lakhs + 0.55 * gb_pred_lakhs

    scored = df.copy()
    scored["ols_fair_lakhs"] = ols_pred_lakhs
    scored["ml_fair_lakhs"] = gb_pred_lakhs
    scored["fair_price_lakhs"] = fair_price_lakhs
    scored["savings_lakhs"] = scored["fair_price_lakhs"] - scored["selling_price_lakhs"]
    scored["discount_pct"] = (scored["savings_lakhs"] / scored["fair_price_lakhs"]) * 100.0
    scored["studentized_resid"] = stud_resid
    scored["cooks_distance"] = cooks_d

    cook_cutoff = 4.0 / len(scored)
    conditions = [
        (np.abs(stud_resid) > 2.8) | (cooks_d > cook_cutoff * 6.0),
        (stud_resid < -0.85) & (scored["discount_pct"] >= 15.0),
        (stud_resid > 0.85) & (scored["discount_pct"] <= -15.0),
    ]
    choices = [
        "Anomalía / Revisión Mecánica",
        "Ganga Estadística (Subvaluado)",
        "Sobreprecio (Sobrevaluado)",
    ]
    scored["deal_category"] = np.select(conditions, choices, default="Precio Justo de Mercado")

    pred_real = fair_price_lakhs
    actual_real = scored["selling_price_lakhs"].to_numpy(dtype=float)
    mape_real = float(np.mean(np.abs(actual_real - pred_real) / np.maximum(actual_real, 0.1)) * 100.0)

    model_metrics = {
        "r2": float(ols_res.rsquared),
        "r2_adj": float(ols_res.rsquared_adj),
        "f_stat": float(ols_res.fvalue),
        "f_pvalue": float(ols_res.f_pvalue),
        "aic": float(ols_res.aic),
        "bic": float(ols_res.bic),
        "n_obs": int(ols_res.nobs),
        "cook_threshold": float(cook_cutoff),
        "hybrid_r2_real": float(r2_score(actual_real, pred_real)),
        "hybrid_mae_lakhs": float(mean_absolute_error(actual_real, pred_real)),
        "hybrid_rmse_lakhs": float(np.sqrt(mean_squared_error(actual_real, pred_real))),
        "hybrid_mape_pct": mape_real,
    }

    return ValuationArtifacts(
        ols_result=ols_res,
        feature_columns=feature_cols,
        smearing_factor=smearing,
        coef_table=coef_table,
        vif_table=vif_table,
        model_metrics=model_metrics,
        cv_comparison_df=cv_comparison_df,
        ml_pipeline_rf=rf_pipe,
        ml_pipeline_gb=gb_pipe,
        scored_catalog=scored,
    )


def predict_single_vehicle(artifacts: ValuationArtifacts, vehicle_specs: dict) -> dict:
    """
    Calcula el valor justo de un vehículo individual con:
    - Intervalo de Confianza de la Media (IC 95%)
    - Intervalo de Predicción Individual (IP 95% para negociación)
    - Consenso con Random Forest y HistGradientBoosting
    - Desglose multiplicativo de factores sobre el precio
    """
    row_df = pd.DataFrame([vehicle_specs])
    row_df["log_km"] = np.log1p(float(vehicle_specs["km_driven"]))
    X_new = _build_ols_design_matrix(row_df, reference_columns=artifacts.feature_columns)

    pred_summary = artifacts.ols_result.get_prediction(X_new).summary_frame(alpha=0.05)
    mean_log = float(pred_summary["mean"].iloc[0])
    ci_low_log = float(pred_summary["mean_ci_lower"].iloc[0])
    ci_high_log = float(pred_summary["mean_ci_upper"].iloc[0])
    pi_low_log = float(pred_summary["obs_ci_lower"].iloc[0])
    pi_high_log = float(pred_summary["obs_ci_upper"].iloc[0])

    smear = artifacts.smearing_factor
    ols_point = float(np.exp(mean_log) * smear)
    ci_low = float(np.exp(ci_low_log) * smear)
    ci_high = float(np.exp(ci_high_log) * smear)
    # Rango práctico de negociación (banda intercuartílica/90% y predicción 95%)
    pi_low = float(np.exp(pi_low_log) * smear)
    pi_high = float(np.exp(pi_high_log) * smear)
    # Banda táctica de negociación (±1 error estándar predictivo alrededor del consenso)
    se_obs = (pi_high_log - mean_log) / 1.96

    ml_input = row_df[["age_years", "log_km", "max_power_bhp", "engine_cc", "mileage_kmpl", "owner_rank", "fuel", "transmission", "seller_type", "brand_tier", "brand"]].copy()
    for c in ["fuel", "transmission", "seller_type", "brand_tier", "brand"]:
        ml_input[c] = ml_input[c].astype(str)
    rf_point = float(np.exp(artifacts.ml_pipeline_rf.predict(ml_input)[0]))
    gb_point = float(np.exp(artifacts.ml_pipeline_gb.predict(ml_input)[0]))
    consensus_point = 0.40 * ols_point + 0.30 * rf_point + 0.30 * gb_point

    negotiation_low = float(consensus_point * np.exp(-0.65 * se_obs))
    negotiation_high = float(consensus_point * np.exp(0.65 * se_obs))

    # Contribuciones en log-escala respecto a un vehículo promedio del mercado
    params = artifacts.ols_result.params
    x_vals = X_new.iloc[0]
    contributions = []
    for col in artifacts.feature_columns:
        if col == "const":
            continue
        contrib_log = float(params[col] * x_vals[col])
        if abs(contrib_log) > 1e-4:
            contributions.append(
                {
                    "Factor": FRIENDLY_LABELS.get(col, col),
                    "Contribucion_Log": contrib_log,
                    "Efecto_Multiplicador_Pct": (np.exp(contrib_log) - 1.0) * 100.0,
                }
            )
    contrib_df = pd.DataFrame(contributions).sort_values("Contribucion_Log", ascending=True)

    return {
        "ols_lakhs": ols_point,
        "rf_lakhs": rf_point,
        "gb_lakhs": gb_point,
        "consensus_lakhs": consensus_point,
        "ci95_mean_low_lakhs": ci_low,
        "ci95_mean_high_lakhs": ci_high,
        "pi95_low_lakhs": pi_low,
        "pi95_high_lakhs": pi_high,
        "negotiation_low_lakhs": negotiation_low,
        "negotiation_high_lakhs": negotiation_high,
        "contributions_df": contrib_df,
    }


# =============================================================================
# 3. MOTOR ACTUARIAL DE DEPRECIACIÓN Y PUNTO ÓPTIMO (APP 2)
# =============================================================================
def _exp_decay_func(t: np.ndarray, alpha: float, lam: float) -> np.ndarray:
    return alpha * np.exp(-lam * t)


def fit_depreciation_curves(d1_df: pd.DataFrame) -> dict:
    """
    Ajusta el modelo exponencial V(t)/V_0 = alpha * exp(-lambda * t) sobre car data.csv
    y detecta matemáticamente el año óptimo ('Sweet Spot') para comprar seminuevo.
    """
    t = d1_df["age_years"].to_numpy(dtype=float)
    y = d1_df["retention_ratio"].to_numpy(dtype=float)

    popt, pcov = optimize.curve_fit(
        _exp_decay_func,
        t,
        y,
        p0=[0.98, 0.11],
        bounds=([0.60, 0.01], [1.15, 0.60]),
        maxfev=10000,
    )
    alpha_hat, lam_hat = float(popt[0]), float(popt[1])
    perr = np.sqrt(np.diag(pcov))
    lam_se = float(perr[1])

    y_hat = _exp_decay_func(t, alpha_hat, lam_hat)
    r2_exp = float(r2_score(y, y_hat))
    annual_compound_loss_pct = (1.0 - np.exp(-lam_hat)) * 100.0
    half_life_years = float(np.log(2.0) / lam_hat)

    # Construcción de curva año por año (0 a 15 años) y búsqueda del Punto Óptimo:
    # Costo total normalizado de propiedad = Pérdida marginal por depreciación anual + Riesgo mecánico creciente con la edad
    ages_grid = np.linspace(0.0, 15.0, 151)
    retention_grid = np.clip(_exp_decay_func(ages_grid, alpha_hat, lam_hat), 0.0, 1.0) * 100.0
    # Pérdida marginal instantánea: |dR/dt| = alpha * lambda * exp(-lambda * t) * 100 (% del valor nuevo perdido en ese año)
    marginal_drop_pct = alpha_hat * lam_hat * np.exp(-lam_hat * ages_grid) * 100.0
    # Índice de desgaste/mantenimiento esperado creciente de forma cuadrática suave con la edad
    wear_penalty_pct = 0.9 + 0.16 * (ages_grid ** 1.65)
    total_annual_pain = marginal_drop_pct + wear_penalty_pct

    sweet_idx = int(np.argmin(total_annual_pain))
    sweet_spot_age = float(ages_grid[sweet_idx])
    sweet_spot_retention = float(retention_grid[sweet_idx])

    curve_df = pd.DataFrame(
        {
            "age_years": ages_grid,
            "retention_pct": retention_grid,
            "cumulative_depr_pct": 100.0 - retention_grid,
            "marginal_annual_drop_pct": marginal_drop_pct,
            "wear_risk_index_pct": wear_penalty_pct,
            "combined_cost_index": total_annual_pain,
        }
    )

    # Curvas segmentadas por Combustible y Transmisión
    segment_curves = []
    for group_col in ["Fuel_Type", "Transmission"]:
        for cat, sub in d1_df.groupby(group_col):
            if len(sub) < 6:
                continue
            try:
                p_sub, _ = optimize.curve_fit(
                    _exp_decay_func,
                    sub["age_years"].to_numpy(dtype=float),
                    sub["retention_ratio"].to_numpy(dtype=float),
                    p0=[0.98, 0.11],
                    bounds=([0.55, 0.01], [1.15, 0.65]),
                )
                a_s, l_s = float(p_sub[0]), float(p_sub[1])
            except Exception:
                a_s, l_s = 1.0, float(sub["annual_depr_rate_pct"].mean() / 100.0)

            for yr in np.linspace(0.5, 12.0, 48):
                segment_curves.append(
                    {
                        "dimension": group_col,
                        "segmento": str(cat),
                        "n": len(sub),
                        "lambda": l_s,
                        "tasa_anual_pct": (1.0 - np.exp(-l_s)) * 100.0,
                        "age_years": float(yr),
                        "retention_pct": float(np.clip(_exp_decay_func(yr, a_s, l_s), 0.0, 1.0) * 100.0),
                    }
                )

    return {
        "alpha": alpha_hat,
        "lambda": lam_hat,
        "lambda_se": lam_se,
        "r2_exp": r2_exp,
        "annual_loss_pct": annual_compound_loss_pct,
        "half_life_years": half_life_years,
        "sweet_spot_age": sweet_spot_age,
        "sweet_spot_retention_pct": sweet_spot_retention,
        "curve_df": curve_df,
        "segment_curves_df": pd.DataFrame(segment_curves),
    }


def simulate_future_resale(
    d1_df: pd.DataFrame,
    current_price_lakhs: float,
    current_age_years: float,
    annual_km_planned: float,
    fuel_type: str = "Petrol",
    transmission: str = "Manual",
    horizon_years: int = 5,
) -> pd.DataFrame:
    """
    Proyecta la curva de reventa futura de un vehículo combinando la tasa actuarial
    de su segmento con penalización/bonificación por intensidad de uso (km/año).
    """
    # Modelo log-lineal de retención sobre car data.csv para capturar edad + km + segmento
    df = d1_df.copy()
    df["log_retention"] = np.log(np.clip(df["retention_ratio"], 0.05, 1.02))
    formula = "log_retention ~ age_years + log_km + C(Fuel_Type) + C(Transmission)"
    res = smf.ols(formula, data=df).fit()

    beta_age = float(res.params.get("age_years", -0.11))
    # Tasa anual base positiva de caída exponencial
    base_lambda = max(-beta_age, 0.04)

    # Ajuste por intensidad de kilometraje frente al uso típico (12,000 km/año)
    km_ratio = annual_km_planned / 12000.0
    km_intensity_adj = 0.018 * (km_ratio - 1.0)

    # Ajuste por combustible y transmisión observado empíricamente
    fuel_adj = -0.015 if fuel_type == "Diesel" else (0.012 if fuel_type in ("CNG", "LPG") else 0.0)
    trans_adj = -0.008 if transmission == "Automatic" else 0.0

    eff_lambda = float(np.clip(base_lambda + km_intensity_adj + fuel_adj + trans_adj, 0.035, 0.35))
    resid_sd = float(np.std(res.resid, ddof=1))

    rows = []
    for step in range(0, horizon_years + 1):
        proj_age = current_age_years + step
        expected_val = current_price_lakhs * np.exp(-eff_lambda * step)
        # La incertidumbre crece con sqrt(step) en procesos estocásticos de valor
        sigma_step = resid_sd * np.sqrt(max(step, 0.15)) if step > 0 else 0.0
        low_95 = expected_val * np.exp(-1.96 * sigma_step) if step > 0 else expected_val
        high_95 = expected_val * np.exp(1.96 * sigma_step) if step > 0 else expected_val
        cum_loss = current_price_lakhs - expected_val
        monthly_cost = (cum_loss / (step * 12.0)) if step > 0 else 0.0

        rows.append(
            {
                "anio_proyeccion": step,
                "edad_vehiculo": proj_age,
                "km_acumulados_adicionales": step * annual_km_planned,
                "valor_esperado_lakhs": float(expected_val),
                "banda_baja_95_lakhs": float(low_95),
                "banda_alta_95_lakhs": float(high_95),
                "perdida_acumulada_lakhs": float(cum_loss),
                "retencion_respecto_hoy_pct": float((expected_val / current_price_lakhs) * 100.0),
                "costo_mensual_depreciacion_lakhs": float(monthly_cost),
                "tasa_anual_efectiva_pct": float((1.0 - np.exp(-eff_lambda)) * 100.0),
            }
        )
    return pd.DataFrame(rows)


def compute_correlations_and_partial(df: pd.DataFrame, target_col: str, age_col: str, km_col: str) -> dict:
    """
    Calcula matrices de Pearson vs Spearman y la Correlación Parcial exacta:
    1) Efecto puro del kilometraje controlando por antigüedad.
    2) Efecto puro de la antigüedad controlando por kilometraje.
    """
    cols = [target_col, age_col, km_col]
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(sub)

    pearson_mat = sub.corr(method="pearson")
    spearman_mat = sub.corr(method="spearman")

    def _partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
        # Residualizar x e y sobre [1, z]
        Z = np.column_stack([np.ones(len(z)), z])
        rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        r_val, _ = stats.pearsonr(rx, ry)
        dfree = len(z) - 3
        t_val = r_val * np.sqrt(dfree / max(1.0 - r_val**2, 1e-12))
        p_val = 2.0 * (1.0 - stats.t.cdf(abs(t_val), df=dfree))
        return float(r_val), float(t_val), float(p_val)

    y_arr = sub[target_col].to_numpy(dtype=float)
    age_arr = sub[age_col].to_numpy(dtype=float)
    km_arr = sub[km_col].to_numpy(dtype=float)
    log_km_arr = np.log1p(km_arr)

    r_biv_age, p_biv_age = stats.pearsonr(age_arr, y_arr)
    rho_biv_age, _ = stats.spearmanr(age_arr, y_arr)

    r_biv_km, p_biv_km = stats.pearsonr(log_km_arr, y_arr)
    rho_biv_km, _ = stats.spearmanr(km_arr, y_arr)

    r_part_age, t_part_age, p_part_age = _partial_corr(age_arr, y_arr, log_km_arr)
    r_part_km, t_part_km, p_part_km = _partial_corr(log_km_arr, y_arr, age_arr)

    summary_table = pd.DataFrame(
        [
            {
                "Relacion": "Antigüedad → Variable Objetivo",
                "Controlando_Por": "Ninguna (Bivariada)",
                "Pearson_r": float(r_biv_age),
                "Spearman_rho": float(rho_biv_age),
                "p_value": float(p_biv_age),
            },
            {
                "Relacion": "Antigüedad → Variable Objetivo (Efecto Puro)",
                "Controlando_Por": "Kilometraje ln(Km + 1)",
                "Pearson_r": r_part_age,
                "Spearman_rho": np.nan,
                "p_value": p_part_age,
            },
            {
                "Relacion": "Kilometraje ln(Km) → Variable Objetivo",
                "Controlando_Por": "Ninguna (Bivariada)",
                "Pearson_r": float(r_biv_km),
                "Spearman_rho": float(rho_biv_km),
                "p_value": float(p_biv_km),
            },
            {
                "Relacion": "Kilometraje ln(Km) → Variable Objetivo (Efecto Puro)",
                "Controlando_Por": "Antigüedad (Años)",
                "Pearson_r": r_part_km,
                "Spearman_rho": np.nan,
                "p_value": p_part_km,
            },
        ]
    )

    return {
        "n": n,
        "pearson_matrix": pearson_mat,
        "spearman_matrix": spearman_mat,
        "partial_age_given_km": {"r": r_part_age, "t": t_part_age, "p": p_part_age},
        "partial_km_given_age": {"r": r_part_km, "t": t_part_km, "p": p_part_km},
        "summary_table": summary_table,
    }


# =============================================================================
# 4. LABORATORIO AUTOMÁTICO DE HIPÓTESIS E INFERENCIA (APP 1 + 2)
# =============================================================================
def run_two_group_inference(
    df: pd.DataFrame,
    group_col: str,
    group_a: str,
    group_b: str,
    metric_col: str,
    alpha: float = 0.05,
) -> dict:
    a = pd.to_numeric(df.loc[df[group_col] == group_a, metric_col], errors="coerce").dropna().to_numpy(dtype=float)
    b = pd.to_numeric(df.loc[df[group_col] == group_b, metric_col], errors="coerce").dropna().to_numpy(dtype=float)

    rng = np.random.default_rng(42)
    sa = a if len(a) <= 5000 else rng.choice(a, 5000, replace=False)
    sb = b if len(b) <= 5000 else rng.choice(b, 5000, replace=False)

    _, p_norm_a = stats.shapiro(sa) if len(sa) >= 3 else (np.nan, 0.0)
    _, p_norm_b = stats.shapiro(sb) if len(sb) >= 3 else (np.nan, 0.0)
    both_normal = bool((p_norm_a >= alpha) and (p_norm_b >= alpha))

    lev_stat, p_levene = stats.levene(a, b, center="median")
    equal_var = bool(p_levene >= alpha)

    t_stat, p_ttest = stats.ttest_ind(a, b, equal_var=equal_var)
    u_stat, p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided")

    # Tamaño del efecto: d de Cohen y correlación biserial de rangos
    pooled_sd = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / max(len(a) + len(b) - 2, 1))
    cohens_d = float((np.mean(a) - np.mean(b)) / pooled_sd) if pooled_sd > 0 else 0.0
    rank_biserial = float(1.0 - (2.0 * u_stat) / (len(a) * len(b)))

    if both_normal:
        chosen_test = "t de Student (Varianzas iguales)" if equal_var else "t de Welch (Varianzas desiguales)"
        chosen_stat = float(t_stat)
        chosen_p = float(p_ttest)
        reason = "Ambos grupos cumplen normalidad (Shapiro-Wilk p ≥ 0.05)."
    else:
        chosen_test = "Mann-Whitney U (No paramétrica)"
        chosen_stat = float(u_stat)
        chosen_p = float(p_mwu)
        reason = "Al menos un grupo presenta asimetría / no normalidad (Shapiro-Wilk p < 0.05); se prioriza inferencia robusta por rangos."

    reject_h0 = bool(chosen_p < alpha)

    return {
        "group_a": group_a,
        "group_b": group_b,
        "n_a": len(a),
        "n_b": len(b),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "iqr_a": float(np.percentile(a, 75) - np.percentile(a, 25)),
        "iqr_b": float(np.percentile(b, 75) - np.percentile(b, 25)),
        "p_norm_a": float(p_norm_a),
        "p_norm_b": float(p_norm_b),
        "levene_stat": float(lev_stat),
        "p_levene": float(p_levene),
        "equal_var": equal_var,
        "t_stat": float(t_stat),
        "p_ttest": float(p_ttest),
        "u_stat": float(u_stat),
        "p_mwu": float(p_mwu),
        "cohens_d": cohens_d,
        "rank_biserial": rank_biserial,
        "chosen_test": chosen_test,
        "chosen_stat": chosen_stat,
        "chosen_p": chosen_p,
        "selection_reason": reason,
        "reject_h0": reject_h0,
    }


def run_multigroup_inference(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
    min_group_size: int = 5,
    alpha: float = 0.05,
) -> dict:
    sub = df[[group_col, metric_col]].dropna().copy()
    sub[metric_col] = pd.to_numeric(sub[metric_col], errors="coerce")
    sub = sub.dropna()

    counts = sub[group_col].value_counts()
    valid_groups = counts[counts >= min_group_size].index.tolist()
    sub = sub[sub[group_col].isin(valid_groups)].reset_index(drop=True)

    arrays = [sub.loc[sub[group_col] == g, metric_col].to_numpy(dtype=float) for g in valid_groups]

    rng = np.random.default_rng(42)
    norm_flags = []
    for arr in arrays:
        samp = arr if len(arr) <= 5000 else rng.choice(arr, 5000, replace=False)
        _, p_s = stats.shapiro(samp) if len(samp) >= 3 else (np.nan, 0.0)
        norm_flags.append(p_s >= alpha)

    lev_stat, p_levene = stats.levene(*arrays, center="median")
    f_stat, p_anova = stats.f_oneway(*arrays)
    h_stat, p_kruskal = stats.kruskal(*arrays)

    # Tamaño del efecto: Eta-cuadrada (ANOVA) y Épsilon-cuadrada (Kruskal)
    grand_mean = float(sub[metric_col].mean())
    ss_between = sum(len(arr) * (float(np.mean(arr)) - grand_mean) ** 2 for arr in arrays)
    ss_total = float(np.sum((sub[metric_col].to_numpy(dtype=float) - grand_mean) ** 2))
    eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0
    n_total = len(sub)
    eps_sq = float(h_stat / ((n_total**2 - 1) / (n_total + 1))) if n_total > 1 else 0.0

    parametric_ok = all(norm_flags) and (p_levene >= alpha)
    chosen_test = "ANOVA de Una Vía (F de Fisher)" if parametric_ok else "Kruskal-Wallis (H por rangos)"
    chosen_p = float(p_anova) if parametric_ok else float(p_kruskal)
    chosen_stat = float(f_stat) if parametric_ok else float(h_stat)

    # Post-hoc Tukey HSD para comparaciones múltiples por pares
    tukey = pairwise_tukeyhsd(
        endog=sub[metric_col].to_numpy(dtype=float),
        groups=sub[group_col].astype(str).to_numpy(),
        alpha=alpha,
    )
    tukey_df = pd.DataFrame(data=tukey._results_table.data[1:], columns=tukey._results_table.data[0])

    group_summary = (
        sub.groupby(group_col)[metric_col]
        .agg(
            n="count",
            media="mean",
            desv_est="std",
            mediana="median",
            q25=lambda s: np.percentile(s, 25),
            q75=lambda s: np.percentile(s, 75),
        )
        .reset_index()
        .sort_values("mediana", ascending=False)
    )

    return {
        "groups": valid_groups,
        "group_summary": group_summary,
        "levene_stat": float(lev_stat),
        "p_levene": float(p_levene),
        "f_stat": float(f_stat),
        "p_anova": float(p_anova),
        "eta_squared": eta_sq,
        "h_stat": float(h_stat),
        "p_kruskal": float(p_kruskal),
        "epsilon_squared": eps_sq,
        "chosen_test": chosen_test,
        "chosen_stat": chosen_stat,
        "chosen_p": chosen_p,
        "reject_h0": bool(chosen_p < alpha),
        "tukey_df": tukey_df,
    }


def run_two_way_anova(df: pd.DataFrame, factor_a: str, factor_b: str, metric_col: str) -> pd.DataFrame:
    """ANOVA Factorial de Dos Vías con efecto de interacción (A * B), filtrando categorías sin soporte muestral."""
    sub = df[[factor_a, factor_b, metric_col]].dropna().copy()
    sub = sub.rename(columns={factor_a: "FactorA", factor_b: "FactorB", metric_col: "Metric"})
    sub["Metric"] = pd.to_numeric(sub["Metric"], errors="coerce")
    sub = sub.dropna()
    valid_a = sub["FactorA"].value_counts()
    valid_b = sub["FactorB"].value_counts()
    sub = sub[
        sub["FactorA"].isin(valid_a[valid_a >= 5].index)
        & sub["FactorB"].isin(valid_b[valid_b >= 5].index)
    ].copy()
    sub["FactorA"] = sub["FactorA"].astype(str)
    sub["FactorB"] = sub["FactorB"].astype(str)

    # Si todas las celdas cruzadas existen, ajustamos interacción completa; si alguna está vacía, efectos principales
    ct = pd.crosstab(sub["FactorA"], sub["FactorB"])
    has_full_cells = bool((ct.to_numpy() > 0).all())
    formula = "Metric ~ C(FactorA) + C(FactorB) + C(FactorA):C(FactorB)" if has_full_cells else "Metric ~ C(FactorA) + C(FactorB)"
    model = smf.ols(formula, data=sub).fit()
    anova_tbl = sm.stats.anova_lm(model, typ=2).reset_index()
    anova_tbl = anova_tbl.rename(
        columns={
            "index": "Fuente_Variacion",
            "sum_sq": "Suma_Cuadrados",
            "df": "Grados_Libertad",
            "F": "Estadistico_F",
            "PR(>F)": "p_value",
        }
    )
    label_map = {
        "C(FactorA)": f"Efecto Principal: {factor_a}",
        "C(FactorB)": f"Efecto Principal: {factor_b}",
        "C(FactorA):C(FactorB)": f"Interacción: {factor_a} × {factor_b}",
        "Residual": "Error Residual",
    }
    anova_tbl["Fuente_Variacion"] = anova_tbl["Fuente_Variacion"].map(lambda x: label_map.get(x, x))
    return anova_tbl


def run_chi_square_association(df: pd.DataFrame, col_a: str, col_b: str, alpha: float = 0.05) -> dict:
    ct = pd.crosstab(df[col_a], df[col_b])
    chi2, p_val, dof, expected = stats.chi2_contingency(ct)
    n = int(ct.to_numpy().sum())
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2 / (n * max(min_dim, 1))))

    if cramers_v < 0.10:
        strength = "Asociación débil / despreciable"
    elif cramers_v < 0.30:
        strength = "Asociación moderada"
    else:
        strength = "Asociación fuerte"

    return {
        "contingency_table": ct,
        "expected_table": pd.DataFrame(expected, index=ct.index, columns=ct.columns),
        "chi2": float(chi2),
        "p_value": float(p_val),
        "dof": int(dof),
        "cramers_v": cramers_v,
        "strength_label": strength,
        "reject_h0": bool(p_val < alpha),
    }
