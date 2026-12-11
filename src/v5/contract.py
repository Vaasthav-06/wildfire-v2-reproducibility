"""Canonical Research V5 data contracts, chronological splits, and India land-mask helpers.

Note: `shapely` and `geopandas` are not installed in the repository virtualenv.
All point-in-polygon and boundary-tolerance computations use `matplotlib.path.Path`
paired with vectorized pure-NumPy point-to-segment Euclidean geometry.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

V5_CONTRACT_VERSION = "5.0"

# Canonical primary observation key and metadata contracts
KEY_COLS: tuple[str, str] = ("cell_id", "acq_date")
TARGET_COL = "fire_detected"
COORD_METADATA_COLS: tuple[str, str] = ("latitude", "longitude")
WEIGHT_COL = "population_weight"
SAMPLING_WEIGHT_COL = "w_sampling"
REGIONAL_WEIGHT_COL = "w_regional"
TOTAL_WEIGHT_COL = "w_total"

# Canonical ERA5 0.25-deg WeatherGrid identifier (119 x 117)
GRID_ID = "83888653e5590676"
CELL_ID_PATTERN = re.compile(r"^[0-9a-f]{16}:\d+:\d+$")

# Default paths (relative to repo root unless overridden)
DEFAULT_INDIA_GEOJSON_PATH = Path("WILDFIRE_WEB/data/india.geojson")
DEFAULT_WORLDCOVER_ERA5_PATH = Path("data/v2/worldcover_2021_era5_v2.parquet")
DEFAULT_DATASET_V2_PATH = Path("data/v2/dataset_v2.parquet")
DEFAULT_DATASET_V5_CLEAN_PATH = Path("data/v5/dataset_v5_clean.parquet")

# Selected mainland-India boundary tolerance:
# 0.25 deg (= 1 ERA5 grid cell width) around the 136-vertex WILDFIRE_WEB/data/india.geojson ring.
DEFAULT_BOUNDARY_TOLERANCE_DEG = 0.25

# Frozen non-overlapping chronological splits
SPLIT_BOUNDARIES: dict[str, dict[str, str]] = {
    "train": {
        "start": "2018-02-01",
        "end": "2022-12-31",
        "role": "model_fit",
    },
    "val": {
        "start": "2023-01-01",
        "end": "2023-09-30",
        "role": "early_stopping_and_calibrated_threshold_selection",
    },
    "cal": {
        "start": "2023-10-01",
        "end": "2023-12-31",
        "role": "post_hoc_calibrator_fit_and_selection",
    },
    "test": {
        "start": "2024-01-01",
        "end": "2025-12-31",
        "role": "untouched_final_eval",
    },
}


def load_india_polygon(geojson_path: Path | str = DEFAULT_INDIA_GEOJSON_PATH) -> np.ndarray:
    """Load the mainland-India GeoJSON outer boundary ring as an (N, 2) [lon, lat] float64 array."""
    path = Path(geojson_path)
    if not path.exists():
        raise FileNotFoundError(f"India boundary GeoJSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features") or []
    if not features:
        raise ValueError(f"No features found in {path}")
    geom = features[0].get("geometry") or {}
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if gtype == "Polygon":
        ring = np.asarray(coords[0], dtype=np.float64)
    elif gtype == "MultiPolygon":
        # Pick largest polygon by vertex count if MultiPolygon is ever supplied
        outer_rings = [np.asarray(poly[0], dtype=np.float64) for poly in coords]
        ring = max(outer_rings, key=len)
    else:
        raise ValueError(f"Unsupported GeoJSON geometry type: {gtype}")
    if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 4:
        raise ValueError(f"Invalid polygon ring shape {ring.shape} in {path}")
    if not np.allclose(ring[0], ring[-1]):
        ring = np.vstack([ring, ring[0]])
    return ring


def distance_to_polygon_deg(
    lons: np.ndarray,
    lats: np.ndarray,
    ring: np.ndarray,
    chunk_size: int = 50000,
) -> np.ndarray:
    """Compute exact minimum Euclidean distance (degrees) from (lon, lat) points to polygon edges."""
    lon_arr = np.asarray(lons, dtype=np.float64)
    lat_arr = np.asarray(lats, dtype=np.float64)
    if lon_arr.shape != lat_arr.shape:
        raise ValueError("lons and lats must have identical shapes")
    n = lon_arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)

    pts = np.column_stack([lon_arr.ravel(), lat_arr.ravel()])
    ax, ay = ring[:-1, 0], ring[:-1, 1]
    bx, by = ring[1:, 0], ring[1:, 1]
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy

    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sub = pts[start:end]
        px = sub[:, 0:1] - ax[None, :]
        py = sub[:, 1:2] - ay[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(seg_len2[None, :] > 0.0, (px * dx[None, :] + py * dy[None, :]) / seg_len2[None, :], 0.0)
        t = np.clip(t, 0.0, 1.0)
        cx = ax[None, :] + t * dx[None, :]
        cy = ay[None, :] + t * dy[None, :]
        d2 = (sub[:, 0:1] - cx) ** 2 + (sub[:, 1:2] - cy) ** 2
        out[start:end] = np.sqrt(d2.min(axis=1))
    return out.reshape(lon_arr.shape)


def is_within_india_boundary(
    lats: np.ndarray | pd.Series,
    lons: np.ndarray | pd.Series,
    tolerance_deg: float = DEFAULT_BOUNDARY_TOLERANCE_DEG,
    geojson_path: Path | str = DEFAULT_INDIA_GEOJSON_PATH,
) -> np.ndarray:
    """Return boolean mask for points inside `india.geojson` or within `tolerance_deg` of its edge.

    Uses `matplotlib.path.Path.contains_points` for strict interior membership (orientation-agnostic)
    combined with exact point-to-segment distance when `tolerance_deg > 0`.
    """
    if tolerance_deg < 0:
        raise ValueError(f"tolerance_deg must be >= 0, got {tolerance_deg}")
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    if lat_arr.shape != lon_arr.shape:
        raise ValueError("lats and lons must have identical shapes")

    ring = load_india_polygon(geojson_path)
    mpl_path = MplPath(ring)
    finite = np.isfinite(lat_arr) & np.isfinite(lon_arr)
    mask = np.zeros(lat_arr.shape, dtype=bool)
    if not finite.any():
        return mask

    pts = np.column_stack([lon_arr[finite], lat_arr[finite]])
    inside = mpl_path.contains_points(pts)
    if tolerance_deg > 0.0:
        outside_idx = np.flatnonzero(~inside)
        if len(outside_idx) > 0:
            dists = distance_to_polygon_deg(pts[outside_idx, 0], pts[outside_idx, 1], ring)
            inside[outside_idx] = dists <= float(tolerance_deg)
    mask[finite] = inside
    return mask


def build_india_land_mask(
    df: pd.DataFrame,
    tolerance_deg: float = DEFAULT_BOUNDARY_TOLERANCE_DEG,
    require_non_water: bool = True,
    require_finite_elevation: bool = True,
    geojson_path: Path | str = DEFAULT_INDIA_GEOJSON_PATH,
) -> pd.Series:
    """Compute canonical mainland-India non-water eligibility mask on a DataFrame with coordinates.

    Deduplicates `(latitude, longitude)` before point-in-polygon checks so multi-million-row
    tables evaluate in milliseconds.
    """
    for col in ("latitude", "longitude"):
        if col not in df.columns:
            raise ValueError(f"Missing required coordinate column: {col}")

    coords = df[["latitude", "longitude"]].drop_duplicates().copy()
    coords["_in_india"] = is_within_india_boundary(
        coords["latitude"].to_numpy(),
        coords["longitude"].to_numpy(),
        tolerance_deg=tolerance_deg,
        geojson_path=geojson_path,
    )
    merged = df[["latitude", "longitude"]].merge(coords, on=["latitude", "longitude"], how="left")
    mask = merged["_in_india"].to_numpy(dtype=bool)

    if require_non_water:
        if "lc_water" in df.columns:
            mask &= df["lc_water"].to_numpy(dtype=np.float32) == 0.0
        elif "raw_lc_code" in df.columns:
            raw_code = df["raw_lc_code"].to_numpy(dtype=np.float64)
            mask &= np.isfinite(raw_code) & (raw_code != 80.0) & (raw_code != 0.0)
        else:
            raise ValueError("require_non_water=True requires `lc_water` or `raw_lc_code` column")

    if require_finite_elevation and "elevation_m" in df.columns:
        mask &= np.isfinite(df["elevation_m"].to_numpy(dtype=np.float64))

    return pd.Series(mask, index=df.index, name="india_land_eligible")


def normalize_keys_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with canonical `cell_id` (str) and UTC-midnight `acq_date` (`datetime64[ns]`)."""
    for col in KEY_COLS:
        if col not in df.columns:
            raise ValueError(f"Missing canonical key column: {col}")
    out = df.copy()
    out["cell_id"] = out["cell_id"].astype(str)
    dt = pd.to_datetime(out["acq_date"], errors="raise")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
    out["acq_date"] = dt.dt.normalize().astype("datetime64[ns]")
    return out


def validate_key_integrity(
    df: pd.DataFrame,
    expected_grid_id: str | None = GRID_ID,
    require_target: bool = False,
) -> dict[str, Any]:
    """Validate canonical V5 observation keys (`cell_id`, `acq_date`) and optional target column."""
    for col in KEY_COLS:
        if col not in df.columns:
            raise ValueError(f"Missing required key column: {col}")
    if df["cell_id"].isna().any() or df["acq_date"].isna().any():
        raise ValueError("Null or NaT values found in canonical key columns")
    n_dup = int(df.duplicated(list(KEY_COLS)).sum())
    if n_dup > 0:
        raise ValueError(f"Found {n_dup} duplicate (cell_id, acq_date) rows")

    cell_series = df["cell_id"].astype(str)
    bad_fmt = int((~cell_series.str.match(CELL_ID_PATTERN)).sum())
    if bad_fmt > 0:
        raise ValueError(f"Found {bad_fmt} malformed cell_id values")
    if expected_grid_id is not None:
        bad_grid = int((~cell_series.str.startswith(f"{expected_grid_id}:")).sum())
        if bad_grid > 0:
            raise ValueError(f"Found {bad_grid} cell_id values not matching grid_id={expected_grid_id}")

    if require_target:
        if TARGET_COL not in df.columns:
            raise ValueError(f"Missing target column: {TARGET_COL}")
        uniq = set(pd.Series(df[TARGET_COL]).dropna().unique().tolist())
        if not uniq.issubset({0, 1}):
            raise ValueError(f"Invalid target values in {TARGET_COL}: {uniq}")

    return {
        "rows": int(len(df)),
        "unique_cells": int(cell_series.nunique()),
        "date_min": str(pd.to_datetime(df["acq_date"]).min().date()),
        "date_max": str(pd.to_datetime(df["acq_date"]).max().date()),
        "duplicate_keys": 0,
    }


def verify_zero_split_overlap(
    split_boundaries: dict[str, dict[str, str]] = SPLIT_BOUNDARIES,
) -> bool:
    """Verify that train -> val -> cal -> test boundaries are strictly chronological and disjoint."""
    ordered = ["train", "val", "cal", "test"]
    prev_end: pd.Timestamp | None = None
    for name in ordered:
        spec = split_boundaries[name]
        s = pd.Timestamp(spec["start"])
        e = pd.Timestamp(spec["end"])
        if s > e:
            raise ValueError(f"Split {name} has start {s} > end {e}")
        if prev_end is not None and s <= prev_end:
            raise ValueError(f"Split {name} start {s} overlaps previous split end {prev_end}")
        prev_end = e
    return True


def assign_split(
    dates: pd.Series | np.ndarray,
    split_boundaries: dict[str, dict[str, str]] = SPLIT_BOUNDARIES,
) -> pd.Series:
    """Map normalized observation dates to `train`, `val`, `cal`, `test`, or `out_of_range`."""
    verify_zero_split_overlap(split_boundaries)
    dt = pd.to_datetime(dates).dt.normalize() if isinstance(dates, pd.Series) else pd.Series(pd.to_datetime(dates)).dt.normalize()
    labels = np.full(len(dt), "out_of_range", dtype=object)
    for name, spec in split_boundaries.items():
        s = pd.Timestamp(spec["start"])
        e = pd.Timestamp(spec["end"])
        mask = (dt >= s) & (dt <= e)
        labels[mask.to_numpy()] = name
    return pd.Series(labels, index=dt.index, name="split")
