from __future__ import annotations

import re
from dataclasses import dataclass
import numpy as np
import pandas as pd

from Dataset import load_raw_datasets

# Tasas de referencia respecto a 1 Lakh INR (100,000 rupias indias)
CURRENCY_CONFIG = {
    "MXN": {
        "label": "MXN (Pesos Mexicanos)",
        "symbol": "$",
        "suffix": " MXN",
        "factor_from_lakhs": 24000.0,  # 1 Lakh INR ≈ $24,000 MXN
        "decimals": 0,
    },
    "USD": {
        "label": "USD (Dólares EE.UU.)",
        "symbol": "$",
        "suffix": " USD",
        "factor_from_lakhs": 1200.0,   # 1 Lakh INR ≈ $1,200 USD
        "decimals": 0,
    },
    "LAKHS": {
        "label": "INR Lakhs (Unidad original)",
        "symbol": "₹",
        "suffix": " L",
        "factor_from_lakhs": 1.0,
        "decimals": 2,
    },
}

MOTORCYCLE_PATTERN = re.compile(
    r"(?:royal enfield|ktm|bajaj|pulsar|avenger|dominar|yamaha|\bfz\b|tvs|apache|jupiter|"
    r"wego|\bsport\b|\bhero\b|splendor|passion|glamour|extreme|hunk|ignitor|karizma|cbz|"
    r"honda cb|cbr|activa|shine|unicorn|dream|twister|stunner|navi|aviator|"
    r"suzuki gixxer|access|swish|hyosung|renegade|mojo|bullet|thunder)",
    flags=re.IGNORECASE,
)

LUXURY_BRANDS = {
    "BMW", "Mercedes-Benz", "Audi", "Volvo", "Jaguar", "Land", "Lexus", "Jeep", "MG", "Kia", "Isuzu"
}
MID_BRANDS = {
    "Toyota", "Honda", "Hyundai", "Volkswagen", "Skoda", "Ford", "Mahindra", "Nissan", "Mitsubishi"
}


@dataclass
class DataQualityAudit:
    d1_raw_rows: int
    d1_duplicates_removed: int
    d1_motorcycles_detected: int
    d1_clean_rows: int
    d1_iqr_outliers: int
    d1_zscore_outliers: int
    d3_raw_rows: int
    d3_duplicates_removed: int
    d3_zero_mileage_fixed: int
    d3_malformed_power_fixed: int
    d3_imputed_counts: dict[str, int]
    d3_clean_rows: int
    d3_iqr_outliers: int
    d3_zscore_outliers: int


def convert_from_lakhs(value_lakhs: float | np.ndarray | pd.Series, currency: str = "MXN", custom_factor: float | None = None):
    factor = custom_factor if custom_factor is not None else CURRENCY_CONFIG[currency]["factor_from_lakhs"]
    return value_lakhs * factor


def format_currency(value_lakhs: float, currency: str = "MXN", custom_factor: float | None = None) -> str:
    if pd.isna(value_lakhs):
        return "N/D"
    cfg = CURRENCY_CONFIG[currency]
    converted = convert_from_lakhs(float(value_lakhs), currency, custom_factor)
    decimals = cfg["decimals"]
    if decimals == 0:
        return f"{cfg['symbol']}{converted:,.0f}{cfg['suffix']}"
    return f"{cfg['symbol']}{converted:,.{decimals}f}{cfg['suffix']}"


def _extract_first_float(series: pd.Series) -> pd.Series:
    extracted = series.astype("string").str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    return pd.to_numeric(extracted, errors="coerce").astype("float64")


def _parse_torque_nm(series: pd.Series) -> pd.Series:
    """Extrae el par motor máximo y homologa unidades kgm -> Nm (1 kgm = 9.80665 Nm)."""
    s = series.astype("string")
    num = _extract_first_float(s)
    has_kgm = s.str.contains("kgm", case=False, na=False).fillna(False).to_numpy(dtype=bool)
    has_nm = s.str.contains("nm", case=False, na=False).fillna(False).to_numpy(dtype=bool)
    num_np = num.to_numpy(dtype="float64")
    is_kgm = has_kgm & (~has_nm)
    # Algunos valores vienen sin etiqueta pero < 42 (claramente kgm en motores automotrices)
    implicit_kgm = (~has_nm) & np.isfinite(num_np) & (num_np > 0) & (num_np < 42)
    factor = np.where(is_kgm | implicit_kgm, 9.80665, 1.0)
    return pd.Series(num_np * factor, index=series.index, dtype="float64")


def _flag_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return (series < lower) | (series > upper)


def _flag_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    std = series.std(ddof=1)
    if std == 0 or pd.isna(std):
        return pd.Series(False, index=series.index)
    z = (series - series.mean()) / std
    return z.abs() > threshold


def build_clean_datasets(
    exclude_motorcycles_d1: bool = True,
    deduplicate_v3: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, DataQualityAudit]:
    """
    Ejecuta el pipeline completo de limpieza, estandarización de unidades,
    imputación estratificada e ingeniería de variables sobre ambos datasets.
    """
    raw = load_raw_datasets()
    d1_raw = raw["depreciation"].copy()
    d3_raw = raw["market_v3"].copy()

    # =========================================================================
    # 1. LIMPIEZA E INGENIERÍA SOBRE car data.csv (Depreciación Exacta)
    # =========================================================================
    d1_raw_rows = len(d1_raw)
    d1_dups = int(d1_raw.duplicated().sum())
    d1 = d1_raw.drop_duplicates().reset_index(drop=True)

    is_moto = d1["Car_Name"].astype("string").str.contains(MOTORCYCLE_PATTERN, na=False).fillna(False).astype(bool) | (
        d1["Present_Price"].astype("float64") < 2.0
    )
    d1["is_motorcycle"] = is_moto
    motos_count = int(is_moto.sum())

    if exclude_motorcycles_d1:
        d1 = d1.loc[~d1["is_motorcycle"]].reset_index(drop=True)

    # Año de referencia del levantamiento (máximo año observado = 2018 -> corte 2018.5)
    ref_year_d1 = float(d1_raw["Year"].max()) + 0.5
    d1["age_years"] = np.maximum(ref_year_d1 - d1["Year"].astype(float), 0.5)
    d1["selling_price_lakhs"] = d1["Selling_Price"].astype(float)
    d1["present_price_lakhs"] = d1["Present_Price"].astype(float)

    # Métricas actuariales de retención y depreciación
    d1["retention_ratio"] = np.clip(d1["selling_price_lakhs"] / d1["present_price_lakhs"], 0.02, 1.05)
    d1["retention_pct"] = d1["retention_ratio"] * 100.0
    d1["depreciation_lakhs"] = d1["present_price_lakhs"] - d1["selling_price_lakhs"]
    d1["depreciation_pct"] = (1.0 - d1["retention_ratio"]) * 100.0
    # Tasa anual compuesta: V_t = V_0 * (1 - r)^t  =>  r = 1 - (V_t / V_0)^(1/t)
    d1["annual_depr_rate_pct"] = (1.0 - np.power(np.clip(d1["retention_ratio"], 0.02, 0.999), 1.0 / d1["age_years"])) * 100.0

    d1["km_driven"] = d1["Kms_Driven"].astype(float)
    d1["km_per_year"] = d1["km_driven"] / d1["age_years"]
    d1["log_selling_price"] = np.log(np.maximum(d1["selling_price_lakhs"], 0.01))
    d1["log_present_price"] = np.log(np.maximum(d1["present_price_lakhs"], 0.01))
    d1["log_km"] = np.log1p(d1["km_driven"])

    d1["outlier_iqr"] = _flag_outliers_iqr(d1["selling_price_lakhs"])
    d1["outlier_zscore"] = _flag_outliers_zscore(d1["selling_price_lakhs"])

    # =========================================================================
    # 2. LIMPIEZA E INGENIERÍA SOBRE Car details v3.csv (Mercado + Mecánica)
    # =========================================================================
    d3_raw_rows = len(d3_raw)
    d3_dups = int(d3_raw.duplicated().sum())
    d3 = d3_raw.drop_duplicates().reset_index(drop=True) if deduplicate_v3 else d3_raw.copy()

    # Extracción de marca y modelo corto
    clean_name = d3["name"].astype("string").str.strip()
    d3["brand"] = clean_name.str.split().str[0].fillna("Other")
    d3["model_short"] = clean_name.str.split().str[:3].str.join(" ")

    # Detección de nulos disfrazados antes de limpiar
    mileage_str = d3["mileage"].astype("string")
    mileage_val = _extract_first_float(mileage_str).to_numpy(dtype="float64")
    is_kmkg = mileage_str.str.contains("km/kg", case=False, na=False).fillna(False).to_numpy(dtype=bool)
    # Homologación energética aproximada: 1 kg GNC ≈ 1.35 L gasolina equivalente
    mileage_val = np.where(is_kmkg, mileage_val / 1.35, mileage_val)
    mileage_series = pd.Series(mileage_val, index=d3.index, dtype="float64")
    zero_mileage_count = int((mileage_series == 0).sum())
    mileage_series = mileage_series.mask(mileage_series <= 0, np.nan)

    power_str = d3["max_power"].astype("string")
    malformed_power_count = int(power_str.notna().sum() - _extract_first_float(power_str).notna().sum())
    power_series = _extract_first_float(power_str)
    power_series = power_series.mask(power_series <= 0, np.nan)

    engine_series = _extract_first_float(d3["engine"])
    engine_series = engine_series.mask(engine_series <= 0, np.nan)

    torque_series = _parse_torque_nm(d3["torque"])
    torque_series = torque_series.mask(torque_series <= 0, np.nan)

    seats_series = pd.to_numeric(d3["seats"], errors="coerce")
    seats_series = seats_series.mask(seats_series <= 0, np.nan)

    d3["mileage_kmpl"] = mileage_series
    d3["engine_cc"] = engine_series
    d3["max_power_bhp"] = power_series
    d3["torque_nm"] = torque_series
    d3["seats_num"] = seats_series

    # Imputación estadística estratificada por (fuel, transmission) usando la mediana
    imputed_counts: dict[str, int] = {}
    for col in ["mileage_kmpl", "engine_cc", "max_power_bhp", "torque_nm", "seats_num"]:
        missing_n = int(d3[col].isna().sum())
        imputed_counts[col] = missing_n
        if missing_n > 0:
            group_med = d3.groupby(["fuel", "transmission"])[col].transform("median")
            d3[col] = d3[col].fillna(group_med).fillna(d3[col].median())

    # Variables económicas y de desgaste
    ref_year_d3 = float(d3_raw["year"].max()) + 0.5  # 2020.5
    d3["age_years"] = np.maximum(ref_year_d3 - d3["year"].astype(float), 0.5)
    d3["selling_price_lakhs"] = d3["selling_price"].astype(float) / 100000.0
    d3["log_selling_price"] = np.log(np.maximum(d3["selling_price_lakhs"], 0.05))
    d3["km_driven"] = d3["km_driven"].astype(float)
    d3["km_per_year"] = d3["km_driven"] / d3["age_years"]
    d3["log_km"] = np.log1p(d3["km_driven"])
    d3["power_per_liter"] = d3["max_power_bhp"] / np.maximum(d3["engine_cc"] / 1000.0, 0.5)

    owner_map = {
        "Test Drive Car": 0,
        "First Owner": 1,
        "Second Owner": 2,
        "Third Owner": 3,
        "Fourth & Above Owner": 4,
    }
    d3["owner_rank"] = d3["owner"].map(owner_map).fillna(1).astype(int)

    # Nivel de segmento de marca para regresiones explicables
    d3["brand_tier"] = np.where(
        d3["brand"].isin(LUXURY_BRANDS),
        "Premium / Lujo",
        np.where(d3["brand"].isin(MID_BRANDS), "Gama Media", "Volumen / Económico"),
    )

    d3["outlier_iqr"] = _flag_outliers_iqr(d3["selling_price_lakhs"])
    d3["outlier_zscore"] = _flag_outliers_zscore(d3["selling_price_lakhs"])

    audit = DataQualityAudit(
        d1_raw_rows=d1_raw_rows,
        d1_duplicates_removed=d1_dups,
        d1_motorcycles_detected=motos_count,
        d1_clean_rows=len(d1),
        d1_iqr_outliers=int(d1["outlier_iqr"].sum()),
        d1_zscore_outliers=int(d1["outlier_zscore"].sum()),
        d3_raw_rows=d3_raw_rows,
        d3_duplicates_removed=d3_dups if deduplicate_v3 else 0,
        d3_zero_mileage_fixed=zero_mileage_count,
        d3_malformed_power_fixed=malformed_power_count,
        d3_imputed_counts=imputed_counts,
        d3_clean_rows=len(d3),
        d3_iqr_outliers=int(d3["outlier_iqr"].sum()),
        d3_zscore_outliers=int(d3["outlier_zscore"].sum()),
    )

    return d1, d3, audit
