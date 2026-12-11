"""Shared feature math used by both Stage 1 training and web serving.

Keeping one implementation guarantees that training and live predictions
calculate humidity, vapor pressure deficit (VPD), wind speed, seasonal month
encodings, and WorldCover land-cover flags in the exact same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_contract import FEATURE_COLS, LAND_COVER_CODES

# Seasonal weights used only by the 14-feature web baseline (N01 comparison)
LEGACY_SEASONAL_WEIGHTS = {
    1: 0.3, 2: 0.7, 3: 0.9, 4: 1.0, 5: 0.9, 6: 0.5,
    7: 0.2, 8: 0.2, 9: 0.3, 10: 0.6, 11: 0.7, 12: 0.4,
}

WEB_14_FEATURE_COLS = [
    "latitude", "longitude",
    "temp", "humidity", "wind",
    "svp", "vpd",
    "month", "month_sin", "month_cos",
    "fire_danger_index", "moisture_stress", "drying_power", "seasonal_heat",
]

NO_LANDCOVER_9_FEATURE_COLS = [
    "month_sin", "month_cos",
    "temp", "humidity", "wind", "vpd",
    "evi", "vpd_wind", "elevation_m",
]


def compute_relative_humidity_from_dewpoint(
    temp_c: np.ndarray, dewpoint_c: np.ndarray
) -> np.ndarray:
    """Compute relative humidity (%) via the Magnus formula (a=17.625, b=243.04)."""
    a, b = 17.625, 243.04
    t = np.asarray(temp_c, dtype=np.float64)
    td = np.asarray(dewpoint_c, dtype=np.float64)
    rh = 100.0 * np.exp((a * td) / (b + td)) / np.exp((a * t) / (b + t))
    return np.clip(rh, 0.0, 100.0).astype(np.float32)


def compute_svp_kpa(temp_c: np.ndarray) -> np.ndarray:
    """Saturation vapor pressure (kPa) via the Tetens formula."""
    t = np.asarray(temp_c, dtype=np.float64)
    return (0.6108 * np.exp((17.27 * t) / (t + 237.3))).astype(np.float32)


def compute_vpd_kpa(temp_c: np.ndarray, humidity_pct: np.ndarray) -> np.ndarray:
    """Vapor pressure deficit (kPa) = es * (1 - RH / 100), clamped >= 0."""
    es = compute_svp_kpa(temp_c).astype(np.float64)
    rh = np.clip(np.asarray(humidity_pct, dtype=np.float64), 0.0, 100.0)
    vpd = np.maximum(es * (1.0 - rh / 100.0), 0.0)
    return vpd.astype(np.float32)


def compute_scalar_wind(u10: np.ndarray, v10: np.ndarray) -> np.ndarray:
    """Scalar 10 m wind speed (m/s) = sqrt(u^2 + v^2)."""
    u = np.asarray(u10, dtype=np.float64)
    v = np.asarray(v10, dtype=np.float64)
    return np.sqrt(u * u + v * v).astype(np.float32)


def add_shared_weather_and_time_features(
    df: pd.DataFrame, date_col: str = "acq_date"
) -> pd.DataFrame:
    """Compute month_sin, month_cos, vpd (if missing), and vpd_wind consistently.

    Why: both training and serving must round/derive interaction terms identically
    so live scores match offline evaluation.
    """
    out = df.copy()
    months = pd.to_datetime(out[date_col]).dt.month.to_numpy()
    out["month_sin"] = np.sin(2.0 * np.pi * months / 12.0).astype(np.float32)
    out["month_cos"] = np.cos(2.0 * np.pi * months / 12.0).astype(np.float32)

    if "vpd" not in out.columns or out["vpd"].isna().any():
        out["vpd"] = compute_vpd_kpa(
            out["temp"].to_numpy(), out["humidity"].to_numpy()
        )
    out["vpd_wind"] = np.round(
        out["vpd"].to_numpy(dtype=np.float64)
        * out["wind"].to_numpy(dtype=np.float64),
        4,
    ).astype(np.float32)
    return out


def encode_worldcover_one_hot(
    codes: np.ndarray, allow_unknown: bool = True
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Convert raw ESA WorldCover codes into the 11 lc_* columns.

    Pixels outside retained local tiles (NaN or unknown code) produce an
    explicit all-zero vector when allow_unknown=True, plus a boolean lc_covered
    mask so we can audit coverage and run covered-only sensitivity tests.
    """
    arr = np.asarray(codes, dtype=np.float64)
    known = np.isin(arr, list(LAND_COVER_CODES.keys()))
    if not allow_unknown and not known.all():
        bad_count = int((~known).sum())
        raise ValueError(f"{bad_count} rows have missing or unknown WorldCover codes")

    encoded: dict[str, np.ndarray] = {}
    for code, col_name in LAND_COVER_CODES.items():
        encoded[col_name] = np.where(known & (arr == code), 1.0, 0.0).astype(np.float32)
    return encoded, known


def build_web14_features(df: pd.DataFrame, date_col: str = "acq_date") -> pd.DataFrame:
    """Build the legacy 14-feature web vector so we can benchmark it fairly (N01)."""
    temp = df["temp"].to_numpy(dtype=np.float64)
    hum = df["humidity"].to_numpy(dtype=np.float64)
    wind = df["wind"].to_numpy(dtype=np.float64)
    months = pd.to_datetime(df[date_col]).dt.month.to_numpy()

    svp = compute_svp_kpa(temp).astype(np.float64)
    vpd = np.maximum(svp * (1.0 - hum / 100.0), 0.0)
    t_factor = np.maximum(0.0, temp - 15.0) / 35.0
    h_factor = np.maximum(0.0, (100.0 - hum) / 100.0)
    w_factor = np.minimum(1.0, wind / 15.0)
    v_factor = np.minimum(1.0, vpd / 5.0)
    fdi = np.round((t_factor * 0.35 + h_factor * 0.30 + w_factor * 0.20 + v_factor * 0.15) * 100.0, 2)
    weights = np.array([LEGACY_SEASONAL_WEIGHTS.get(int(m), 0.5) for m in months], dtype=np.float64)

    return pd.DataFrame(
        {
            "latitude": df["latitude"].to_numpy(dtype=np.float32),
            "longitude": df["longitude"].to_numpy(dtype=np.float32),
            "temp": temp.astype(np.float32),
            "humidity": hum.astype(np.float32),
            "wind": wind.astype(np.float32),
            "svp": np.round(svp, 4).astype(np.float32),
            "vpd": np.round(vpd, 4).astype(np.float32),
            "month": months.astype(np.float32),
            "month_sin": np.round(np.sin(2.0 * np.pi * months / 12.0), 6).astype(np.float32),
            "month_cos": np.round(np.cos(2.0 * np.pi * months / 12.0), 6).astype(np.float32),
            "fire_danger_index": fdi.astype(np.float32),
            "moisture_stress": np.round(1.0 - hum / 100.0, 4).astype(np.float32),
            "drying_power": np.round(wind * vpd, 4).astype(np.float32),
            "seasonal_heat": np.round(temp * weights * 5.0, 2).astype(np.float32),
        },
        index=df.index,
    )[WEB_14_FEATURE_COLS]
