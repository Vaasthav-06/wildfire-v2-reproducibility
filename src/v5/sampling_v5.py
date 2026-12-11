"""Research V5 Date-Conditional Negative Sampling (DCNS), prevalence, and weighting module.

Implements:
- Audit of legacy v2 DCNS controls vs mainland-India non-water domain (`dataset_v5_clean.parquet`)
- Extraction of ALL raw SNPP FIRMS detection keys (including low-confidence & < 1 MW FRP)
  for strict 3x3 (`exclusion_cells=1`) exclusion of uncertain fire observations
- Eligible-domain daily fire prevalence estimation on Train/Val (zero Test tuning)
- Ratio feasibility, ecological coverage, and RAM/VRAM analysis for 1:1, 1:2, 1:3, 1:5, 1:10
- Deterministic ecologically stratified hard-negative DCNS (`1:3` selected) with bounded
  shortfall- & stratum-debiasing `w_sampling`
- Clean India-masked 1:1 balanced benchmark (`val`, `cal`, `test`) and representative
  prevalence-aware 2024-2025 background evaluation dataset (`background_eval_v5.parquet`)
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.warp import transform as rio_transform

from src.data.grid import WeatherGrid
from src.v5.contract import (
    DEFAULT_BOUNDARY_TOLERANCE_DEG,
    DEFAULT_DATASET_V2_PATH,
    DEFAULT_DATASET_V5_CLEAN_PATH,
    DEFAULT_INDIA_GEOJSON_PATH,
    DEFAULT_WORLDCOVER_ERA5_PATH,
    GRID_ID,
    KEY_COLS,
    SPLIT_BOUNDARIES,
    TARGET_COL,
    assign_split,
    is_within_india_boundary,
    normalize_keys_df,
    validate_key_integrity,
)

DEFAULT_SAMPLING_CONFIG_PATH = Path("research_v5/configs/sampling.yaml")
DEFAULT_SAMPLING_TRAIN_PATH = Path("data/v5/sampling_v5_train.parquet")
DEFAULT_BACKGROUND_EVAL_PATH = Path("data/v5/background_eval_v5.parquet")
DEFAULT_SAMPLE_WEIGHTS_PATH = Path("data/v5/sample_weights_v5.parquet")
DEFAULT_RATIO_DISTRIBUTIONS_PATH = Path("data/v5/dcns_ratio_distributions.json")

DEFAULT_ERA5_2018_PATH = Path("data/raw/era5/era5_2018_instant.nc")
DEFAULT_EVI_CUBE_PATH = Path("data/v2/evi_monthly_cube.npz")
DEFAULT_EVI_2017_12_TIF = Path("wildfire-downloads/evi/gee_monthly/2017_12/MOD13A3_061_2017_12.tif")
DEFAULT_SRTM_PATH = Path("data/raw/srtm_india.tif")

DEFAULT_FIRMS_SOURCES: tuple[dict[str, str], ...] = (
    {"label": "SNPP_2018_2023", "path": "data/raw/fire_archive_SV-C2_761772.csv"},
    {
        "label": "SNPP_2024",
        "path": "wildfire-downloads/firms/DL_FIRE_SV-C2_862435/fire_archive_SV-C2_862435.csv",
    },
    {
        "label": "SNPP_2025",
        "path": "wildfire-downloads/firms/DL_FIRE_SV-C2_862437/fire_archive_SV-C2_862437.csv",
    },
)

ECOLOGICAL_STRATA: tuple[str, ...] = (
    "forest_tree",
    "cropland",
    "grass_shrub",
    "sparse_other",
)

# Target ecological hard-negative shares (94% vegetated/cropland vs 6% sparse/snow/urban)
# derived from Train fire exposure rather than uniform 10.8% sparse/snow/desert weighting.
STRATIFIED_TARGET_SHARES: dict[str, float] = {
    "forest_tree": 0.32,
    "cropland": 0.46,
    "grass_shrub": 0.16,
    "sparse_other": 0.06,
}

SEASON_MAP: dict[int, str] = {
    1: "Winter_JF",
    2: "Winter_JF",
    3: "Pre_Monsoon_MAM",
    4: "Pre_Monsoon_MAM",
    5: "Pre_Monsoon_MAM",
    6: "Monsoon_JJAS",
    7: "Monsoon_JJAS",
    8: "Monsoon_JJAS",
    9: "Monsoon_JJAS",
    10: "Post_Monsoon_OND",
    11: "Post_Monsoon_OND",
    12: "Post_Monsoon_OND",
}


def assign_ecological_stratum(raw_lc_code: pd.Series | np.ndarray) -> pd.Series:
    """Map ESA WorldCover 2021 codes to 4 disjoint non-water ecological strata."""
    codes = pd.Series(raw_lc_code).astype(int)
    out = np.full(len(codes), "sparse_other", dtype=object)
    out[codes.to_numpy() == 10] = "forest_tree"
    out[codes.to_numpy() == 40] = "cropland"
    out[np.isin(codes.to_numpy(), [20, 30])] = "grass_shrub"
    return pd.Series(out, index=codes.index, name="stratum").astype(str)


def load_weather_grid(era5_path: Path | str = DEFAULT_ERA5_2018_PATH) -> WeatherGrid:
    """Load the canonical 119 x 117 ERA5 WeatherGrid without loading full weather arrays."""
    with xr.open_dataset(era5_path, engine="netcdf4") as ds:
        grid = WeatherGrid(ds["latitude"].values, ds["longitude"].values)
    if grid.grid_id != GRID_ID:
        raise ValueError(f"Expected GRID_ID={GRID_ID}, got {grid.grid_id}")
    return grid


def load_eligible_india_cells(
    worldcover_path: Path | str = DEFAULT_WORLDCOVER_ERA5_PATH,
    srtm_path: Path | str = DEFAULT_SRTM_PATH,
    geojson_path: Path | str = DEFAULT_INDIA_GEOJSON_PATH,
    tolerance_deg: float = DEFAULT_BOUNDARY_TOLERANCE_DEG,
) -> pd.DataFrame:
    """Return the verified 4,694 mainland-India non-water WeatherGrid cells with finite SRTM."""
    wc = pd.read_parquet(worldcover_path)
    in_india = is_within_india_boundary(
        wc["latitude"], wc["longitude"], tolerance_deg=tolerance_deg, geojson_path=geojson_path
    )
    non_water = (wc["raw_lc_code"] != 80) & (wc["raw_lc_code"] != 0)
    elig = wc.loc[in_india & non_water].copy().reset_index(drop=True)

    # Verify finite SRTM elevation at cell centers
    with rasterio.open(srtm_path) as src:
        coords = list(zip(elig["longitude"].to_numpy(dtype=np.float64), elig["latitude"].to_numpy(dtype=np.float64)))
        b = src.bounds
        elev = np.array(
            [
                float(arr[0])
                if (b.left <= x < b.right and b.bottom < y <= b.top and not np.ma.is_masked(arr[0]))
                else np.nan
                for (x, y), arr in zip(coords, src.sample(coords, masked=True))
            ],
            dtype=np.float32,
        )
    elig["elevation_m"] = elev
    elig = elig.loc[np.isfinite(elig["elevation_m"])].copy()

    parts = elig["cell_id"].astype(str).str.split(":", expand=True)
    elig["lat_index"] = parts[1].astype(np.int32)
    elig["lon_index"] = parts[2].astype(np.int32)
    elig["latitude"] = elig["latitude"].astype(np.float32)
    elig["longitude"] = elig["longitude"].astype(np.float32)
    elig["stratum"] = assign_ecological_stratum(elig["raw_lc_code"])
    stratum_rank = {s: i for i, s in enumerate(ECOLOGICAL_STRATA)}
    elig["stratum_idx"] = elig["stratum"].map(stratum_rank).astype(np.int32)
    elig = elig.sort_values("cell_id").reset_index(drop=True)
    return elig


def load_all_raw_firms_detection_keys(
    grid: WeatherGrid,
    firms_sources: tuple[dict[str, str], ...] = DEFAULT_FIRMS_SOURCES,
    start_date: str = "2018-02-01",
    end_date: str = "2025-12-31",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load ALL raw SNPP FIRMS detections (all confidence levels, all FRP) for 3x3 exclusion.

    Unlike `build_dataset_v2.py` which applied `_vectorised_landmass_filter()` prior to building
    `all_detection_keys`, we map every detection across the entire `WeatherGrid` so detections
    just outside border tolerances still exert their 3x3 spatial buffer onto border cells.
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    key_frames: list[pd.DataFrame] = []
    source_stats: list[dict[str, Any]] = []
    total_low_conf = 0
    total_low_frp = 0
    total_in_window = 0

    for src in firms_sources:
        p = Path(src["path"])
        if not p.exists():
            raise FileNotFoundError(f"Missing FIRMS archive: {p}")
        df = pd.read_csv(
            p,
            usecols=["latitude", "longitude", "acq_date", "confidence", "frp"],
            low_memory=False,
        )
        df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce").dt.normalize()
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df["frp"] = pd.to_numeric(df["frp"], errors="coerce")
        df = df.dropna(subset=["latitude", "longitude", "acq_date"])
        df = df.loc[df["acq_date"].between(start_ts, end_ts)].copy()

        low_conf = int((df["confidence"].astype(str).str.lower() == "l").sum())
        low_frp = int((df["frp"] < 1.0).sum())
        total_low_conf += low_conf
        total_low_frp += low_frp
        total_in_window += len(df)

        mapped = grid.map_points(df["latitude"].to_numpy(), df["longitude"].to_numpy())
        grid_valid_mask = mapped["grid_valid"].to_numpy(dtype=bool)
        df = df.reset_index(drop=True)
        df["cell_id"] = mapped["cell_id"].to_numpy()
        df["lat_index"] = mapped["lat_index"].to_numpy(dtype=np.int32)
        df["lon_index"] = mapped["lon_index"].to_numpy(dtype=np.int32)
        df = df.loc[grid_valid_mask, ["cell_id", "acq_date", "lat_index", "lon_index"]].drop_duplicates(
            subset=["cell_id", "acq_date"]
        )
        key_frames.append(df)
        source_stats.append(
            {
                "label": src["label"],
                "rows_in_date_window": int(len(mapped)),
                "low_confidence_rows": low_conf,
                "low_frp_lt_1mw_rows": low_frp,
                "unique_cell_days": int(len(df)),
            }
        )
        del mapped
        gc.collect()

    all_keys = (
        pd.concat(key_frames, ignore_index=True)
        .drop_duplicates(subset=["cell_id", "acq_date"])
        .sort_values(["acq_date", "cell_id"])
        .reset_index(drop=True)
    )
    audit = {
        "sources": source_stats,
        "total_raw_rows_in_window": int(total_in_window),
        "total_low_confidence_rows_excluded_from_controls": int(total_low_conf),
        "total_low_frp_rows_excluded_from_controls": int(total_low_frp),
        "unique_all_detection_cell_days": int(len(all_keys)),
    }
    return all_keys, audit


def build_det_by_date_lookup(all_detection_keys: pd.DataFrame) -> dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]]:
    """Group all raw detection keys by `acq_date` into `(lat_index, lon_index)` arrays."""
    return {
        pd.Timestamp(dt): (
            grp["lat_index"].to_numpy(dtype=np.int32),
            grp["lon_index"].to_numpy(dtype=np.int32),
        )
        for dt, grp in all_detection_keys.groupby("acq_date", sort=False)
    }


def build_evi_eligibility_matrix(
    eligible_cells_df: pd.DataFrame,
    evi_cube_path: Path | str = DEFAULT_EVI_CUBE_PATH,
    evi_2017_12_tif: Path | str = DEFAULT_EVI_2017_12_TIF,
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Build `(n_months, n_cells)` finite EVI matrix (`2017-12..2025-12`) + Train climatology mask.

    Matches Agent 2 (`src/v5/features_v5.py`) eligibility:
    - Both `M-1` and `M-2` EVI must be finite for `(cell_id, acq_date)`
    - Train-only cell-month climatology (`2018-01..2022-11`) for calendar month `M-1` must be finite
    """
    evi_npz = np.load(evi_cube_path, allow_pickle=False)
    evi_months = [str(m) for m in evi_npz["months"].tolist()]
    evi_cube = evi_npz["evi_cube"]  # (96, 119, 117)

    la = eligible_cells_df["lat_index"].to_numpy(dtype=np.int32)
    lo = eligible_cells_df["lon_index"].to_numpy(dtype=np.int32)
    evi_sub = evi_cube[:, la, lo].astype(np.float32)  # (96, 4694)

    with rasterio.open(evi_2017_12_tif) as src:
        xs, ys = rio_transform(
            "EPSG:4326",
            src.crs,
            eligible_cells_df["longitude"].astype(float).tolist(),
            eligible_cells_df["latitude"].astype(float).tolist(),
        )
        b = src.bounds
        vals_2017_12 = np.array(
            [
                float(arr[0])
                if (b.left <= x < b.right and b.bottom < y <= b.top and not np.ma.is_masked(arr[0]))
                else np.nan
                for (x, y), arr in zip(zip(xs, ys), src.sample(zip(xs, ys), masked=True))
            ],
            dtype=np.float32,
        )
    if np.isfinite(vals_2017_12).any() and np.nanmax(vals_2017_12) > 2.0:
        vals_2017_12 = vals_2017_12 / np.float32(10000.0)
    vals_2017_12[(vals_2017_12 < -0.2) | (vals_2017_12 > 1.0)] = np.nan

    evi_all = np.vstack([vals_2017_12[None, :], evi_sub])  # (97, 4694)
    months_all = ["2017-12"] + evi_months
    month_to_idx = {m: i for i, m in enumerate(months_all)}
    evi_finite = np.isfinite(evi_all)

    # Train M-1 calendar-month climatology finiteness (2018-01..2022-11)
    train_m1_mask = np.array(["2018-01" <= m <= "2022-11" for m in months_all])
    cal_months = np.array([int(m.split("-")[1]) for m in months_all])
    train_clim_finite = np.zeros((13, len(eligible_cells_df)), dtype=bool)
    for cm in range(1, 13):
        sel = train_m1_mask & (cal_months == cm)
        train_clim_finite[cm] = evi_finite[sel].any(axis=0)

    return month_to_idx, evi_finite, train_clim_finite


def compute_row_evi_eligibility(
    df_keys: pd.DataFrame,
    cell_to_idx: dict[str, int],
    month_to_idx: dict[str, int],
    evi_finite: np.ndarray,
    train_clim_finite: np.ndarray,
) -> np.ndarray:
    """Evaluate exact `(cell_id, acq_date)` M-1 + M-2 + Train-clim EVI eligibility mask."""
    cidx = df_keys["cell_id"].astype(str).map(cell_to_idx)
    valid_c = cidx.notna().to_numpy()
    dates = pd.to_datetime(df_keys["acq_date"]).dt.normalize()
    m1_p = dates.dt.to_period("M") - 1
    m2_p = dates.dt.to_period("M") - 2
    m1_i = m1_p.astype(str).map(month_to_idx)
    m2_i = m2_p.astype(str).map(month_to_idx)
    valid_m = m1_i.notna().to_numpy() & m2_i.notna().to_numpy()

    out = np.zeros(len(df_keys), dtype=bool)
    ok = valid_c & valid_m
    if not ok.any():
        return out
    ci = cidx.loc[ok].to_numpy(dtype=np.int32)
    m1 = m1_i.loc[ok].to_numpy(dtype=np.int32)
    m2 = m2_i.loc[ok].to_numpy(dtype=np.int32)
    cm = m1_p.loc[ok].dt.month.to_numpy(dtype=np.int32)
    out[ok] = evi_finite[m1, ci] & evi_finite[m2, ci] & train_clim_finite[cm, ci]
    return out


def compute_daily_eligible_pool_indices(
    day: pd.Timestamp,
    all_la: np.ndarray,
    all_lo: np.ndarray,
    n_lat: int,
    n_lon: int,
    month_to_idx: dict[str, int],
    evi_finite: np.ndarray,
    train_clim_finite: np.ndarray,
    det_by_date: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]],
    exclusion_cells: int = 1,
) -> np.ndarray:
    """Return 1D indices into `eligible_cells_df` for background cells eligible on `day`."""
    p_m1 = day.to_period("M") - 1
    p_m2 = day.to_period("M") - 2
    m1_str = str(p_m1)
    m2_str = str(p_m2)
    if m1_str not in month_to_idx or m2_str not in month_to_idx:
        return np.empty(0, dtype=np.int32)

    m1_i = month_to_idx[m1_str]
    m2_i = month_to_idx[m2_str]
    cm = int(p_m1.month)
    elig = evi_finite[m1_i] & evi_finite[m2_i] & train_clim_finite[cm]

    if day in det_by_date:
        d_la, d_lo = det_by_date[day]
        grid_ok = np.ones((n_lat, n_lon), dtype=bool)
        for dy in range(-exclusion_cells, exclusion_cells + 1):
            for dx in range(-exclusion_cells, exclusion_cells + 1):
                yy = np.clip(d_la + dy, 0, n_lat - 1)
                xx = np.clip(d_lo + dx, 0, n_lon - 1)
                grid_ok[yy, xx] = False
        elig &= grid_ok[all_la, all_lo]

    return np.flatnonzero(elig).astype(np.int32)


def audit_existing_dcns(
    dataset_v2_path: Path | str,
    dataset_v5_clean_path: Path | str,
    all_detection_keys: pd.DataFrame,
    grid: WeatherGrid,
    exclusion_cells: int = 1,
) -> dict[str, Any]:
    """Audit legacy v2 and M1 v5_clean DCNS controls for collisions, leakage, and balance."""
    v2_meta = pd.read_parquet(
        dataset_v2_path,
        columns=["cell_id", "acq_date", "fire_detected"],
    )
    v2_pos = int((v2_meta[TARGET_COL] == 1).sum())
    v2_neg = int((v2_meta[TARGET_COL] == 0).sum())
    del v2_meta
    gc.collect()

    v5 = pd.read_parquet(
        dataset_v5_clean_path,
        columns=[
            "cell_id",
            "acq_date",
            "lat_index",
            "lon_index",
            TARGET_COL,
            "inclusion_probability",
            "population_weight",
            "eligible_background_count",
        ],
    )
    v5["split"] = assign_split(v5["acq_date"])
    v5_neg = v5.loc[v5[TARGET_COL] == 0].copy()
    v5_pos = v5.loc[v5[TARGET_COL] == 1].copy()

    # Check 3x3 collision with ALL raw SNPP detections across retained controls
    det_by_date = build_det_by_date_lookup(all_detection_keys)
    n_lat, n_lon = len(grid.lat), len(grid.lon)
    collisions = 0
    for day, grp in v5_neg.groupby("acq_date", sort=False):
        ts = pd.Timestamp(day)
        if ts not in det_by_date:
            continue
        d_la, d_lo = det_by_date[ts]
        excl = np.zeros((n_lat, n_lon), dtype=bool)
        for dy in range(-exclusion_cells, exclusion_cells + 1):
            for dx in range(-exclusion_cells, exclusion_cells + 1):
                excl[np.clip(d_la + dy, 0, n_lat - 1), np.clip(d_lo + dx, 0, n_lon - 1)] = True
        collisions += int(
            excl[grp["lat_index"].to_numpy(dtype=np.int32), grp["lon_index"].to_numpy(dtype=np.int32)].sum()
        )

    split_summary = {}
    for sp in ("train", "val", "cal", "test"):
        sub = v5.loc[v5["split"] == sp]
        sp_pos = int((sub[TARGET_COL] == 1).sum())
        sp_neg = int((sub[TARGET_COL] == 0).sum())
        split_summary[sp] = {
            "rows": int(len(sub)),
            "positives": sp_pos,
            "controls": sp_neg,
            "positive_pct": round(float(sp_pos / max(len(sub), 1) * 100.0), 2),
        }

    return {
        "v2_total_rows": int(v2_pos + v2_neg),
        "v2_positives": v2_pos,
        "v2_controls": v2_neg,
        "v5_clean_total_rows": int(len(v5)),
        "v5_clean_positives": int(len(v5_pos)),
        "v5_clean_controls": int(len(v5_neg)),
        "controls_dropped_outside_india_or_water": int(v2_neg - len(v5_neg)),
        "controls_dropped_pct_of_v2": round(float((v2_neg - len(v5_neg)) / v2_neg * 100.0), 2),
        "retained_controls_3x3_raw_firms_collisions": int(collisions),
        "v5_clean_retained_control_inclusion_prob_min": float(v5_neg["inclusion_probability"].min()),
        "v5_clean_retained_control_inclusion_prob_mean": float(v5_neg["inclusion_probability"].mean()),
        "v5_clean_retained_control_inclusion_prob_max": float(v5_neg["inclusion_probability"].max()),
        "v5_clean_retained_control_elig_bg_min": int(v5_neg["eligible_background_count"].min()),
        "v5_clean_retained_control_elig_bg_mean": round(float(v5_neg["eligible_background_count"].mean()), 1),
        "v5_clean_retained_control_elig_bg_max": int(v5_neg["eligible_background_count"].max()),
        "split_imbalance_after_m1_clip": split_summary,
    }


def estimate_domain_prevalence(
    pos_pre_test_df: pd.DataFrame,
    eligible_cells_df: pd.DataFrame,
    month_to_idx: dict[str, int],
    evi_finite: np.ndarray,
    train_clim_finite: np.ndarray,
    splits_to_report: tuple[str, ...] = ("train", "val", "cal"),
) -> dict[str, Any]:
    """Estimate realistic daily fire detection prevalence on `train` (and `val`/`cal` diagnostics).

    Never touches `test` (2024-2025) labels.
    """
    df = pos_pre_test_df.copy()
    df["split"] = assign_split(df["acq_date"])

    results: dict[str, Any] = {}
    for sp in splits_to_report:
        spec = SPLIT_BOUNDARIES[sp]
        all_days = pd.date_range(spec["start"], spec["end"], freq="D")
        sub = df.loc[df["split"] == sp].copy()
        daily_counts = sub.groupby("acq_date").size()

        elig_per_day = []
        pos_per_day = []
        months_per_day = []
        for d in all_days:
            p_m1 = d.to_period("M") - 1
            p_m2 = d.to_period("M") - 2
            m1_i = month_to_idx[str(p_m1)]
            m2_i = month_to_idx[str(p_m2)]
            n_elig = int((evi_finite[m1_i] & evi_finite[m2_i] & train_clim_finite[int(p_m1.month)]).sum())
            elig_per_day.append(n_elig)
            pos_per_day.append(int(daily_counts.get(d, 0)))
            months_per_day.append(int(d.month))

        elig_arr = np.asarray(elig_per_day, dtype=np.float64)
        pos_arr = np.asarray(pos_per_day, dtype=np.float64)
        daily_prev = pos_arr / elig_arr
        fire_day_mask = pos_arr > 0

        seasonal: dict[str, Any] = {}
        seasons_arr = np.array([SEASON_MAP[m] for m in months_per_day])
        for sname in ("Winter_JF", "Pre_Monsoon_MAM", "Monsoon_JJAS", "Post_Monsoon_OND"):
            sm = seasons_arr == sname
            if not sm.any():
                continue
            seasonal[sname] = {
                "calendar_days": int(sm.sum()),
                "total_positives": int(pos_arr[sm].sum()),
                "total_eligible_cell_days": int(elig_arr[sm].sum()),
                "prevalence_all_days": round(float(pos_arr[sm].sum() / elig_arr[sm].sum()), 6),
                "mean_daily_positives": round(float(pos_arr[sm].mean()), 2),
                "max_daily_positives": int(pos_arr[sm].max()),
            }

        results[sp] = {
            "calendar_days": int(len(all_days)),
            "fire_days": int(fire_day_mask.sum()),
            "total_positives": int(pos_arr.sum()),
            "total_eligible_cell_days": int(elig_arr.sum()),
            "mean_daily_eligible_cells": round(float(elig_arr.mean()), 2),
            "prevalence_all_calendar_days": round(float(pos_arr.sum() / elig_arr.sum()), 6),
            "prevalence_fire_days_only": round(
                float(pos_arr[fire_day_mask].sum() / elig_arr[fire_day_mask].sum()), 6
            ),
            "daily_prevalence_median": round(float(np.median(daily_prev)), 6),
            "daily_prevalence_p95": round(float(np.percentile(daily_prev, 95)), 6),
            "daily_prevalence_max": round(float(daily_prev.max()), 6),
            "implied_neg_to_pos_ratio_all_days": round(
                float((elig_arr.sum() - pos_arr.sum()) / max(pos_arr.sum(), 1.0)), 2
            ),
            "seasonal": seasonal,
        }
    return results


def allocate_stratified_counts(
    avail_counts: np.ndarray,
    n_sample: int,
    target_shares: np.ndarray,
) -> np.ndarray:
    """Deterministic water-filling integer allocation across strata capped by `avail_counts`."""
    n_s = len(avail_counts)
    alloc = np.zeros(n_s, dtype=np.int64)
    remaining = int(n_sample)
    if remaining <= 0 or int(avail_counts.sum()) == 0:
        return alloc
    if remaining >= int(avail_counts.sum()):
        return avail_counts.astype(np.int64).copy()

    active = avail_counts > 0
    while remaining > 0 and active.any():
        weights = target_shares * active
        w_sum = float(weights.sum())
        if w_sum <= 0.0:
            weights = active.astype(np.float64)
            w_sum = float(weights.sum())
        ideal = remaining * (weights / w_sum)
        add = np.floor(ideal).astype(np.int64)
        cap = avail_counts - alloc
        add = np.minimum(add, cap)
        if int(add.sum()) == 0:
            rem_frac = ideal - add
            for idx in np.argsort(-rem_frac):
                if remaining == 0:
                    break
                if alloc[idx] < avail_counts[idx]:
                    alloc[idx] += 1
                    remaining -= 1
            break
        alloc += add
        remaining -= int(add.sum())
        active = (avail_counts - alloc) > 0
    return alloc


def sample_dcns_controls(
    pos_df: pd.DataFrame,
    eligible_cells_df: pd.DataFrame,
    det_by_date: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]],
    month_to_idx: dict[str, int],
    evi_finite: np.ndarray,
    train_clim_finite: np.ndarray,
    n_lat: int,
    n_lon: int,
    target_ratio: int = 3,
    mode: str = "stratified_ecological",
    target_shares: dict[str, float] | None = None,
    exclusion_cells: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic, duplicate-free DCNS negative controls for a split's positives.

    When `mode == 'stratified_ecological'`, controls are allocated across the 4 ecological
    strata (`forest_tree`, `cropland`, `grass_shrub`, `sparse_other`) using `target_shares`,
    sampled without replacement (`0` duplicates), and assigned exact within-day stratum +
    shortfall-debiasing training weights `w_sampling` so that:
      - sum(w_sampling on day d controls) == target_ratio * n_pos(d)
      - weighted stratum proportions on day d == true eligible proportions N_{d,s} / N_d
    """
    if target_ratio < 1:
        raise ValueError(f"target_ratio must be >= 1, got {target_ratio}")
    if mode not in ("uniform", "stratified_ecological"):
        raise ValueError(f"Unsupported sampling mode: {mode}")

    shares_dict = target_shares or STRATIFIED_TARGET_SHARES
    shares_arr = np.array([float(shares_dict[s]) for s in ECOLOGICAL_STRATA], dtype=np.float64)
    shares_arr = shares_arr / shares_arr.sum()

    all_la = eligible_cells_df["lat_index"].to_numpy(dtype=np.int32)
    all_lo = eligible_cells_df["lon_index"].to_numpy(dtype=np.int32)
    stratum_idx_arr = eligible_cells_df["stratum_idx"].to_numpy(dtype=np.int32)

    rng = np.random.default_rng(seed)

    ci_parts: list[np.ndarray] = []
    date_parts: list[np.ndarray] = []
    inc_parts: list[np.ndarray] = []
    pop_parts: list[np.ndarray] = []
    ws_parts: list[np.ndarray] = []
    elig_parts: list[np.ndarray] = []

    daily_pos = pos_df.groupby("acq_date", sort=True).size()
    for day, n_pos_raw in daily_pos.items():
        day_ts = pd.Timestamp(day)
        n_pos = int(n_pos_raw)
        pool = compute_daily_eligible_pool_indices(
            day=day_ts,
            all_la=all_la,
            all_lo=all_lo,
            n_lat=n_lat,
            n_lon=n_lon,
            month_to_idx=month_to_idx,
            evi_finite=evi_finite,
            train_clim_finite=train_clim_finite,
            det_by_date=det_by_date,
            exclusion_cells=exclusion_cells,
        )
        n_elig = len(pool)
        if n_elig == 0:
            raise ValueError(f"Zero eligible background cells on {day_ts}")

        n_need = min(int(target_ratio * n_pos), n_elig)
        shortfall_factor = (float(target_ratio) * float(n_pos)) / float(n_need)

        if mode == "uniform":
            picked = pool if n_need == n_elig else rng.choice(pool, size=n_need, replace=False)
            p_inc = float(n_need) / float(n_elig)
            pop_w = float(n_elig) / float(n_need)
            ci_parts.append(picked.astype(np.int32))
            date_parts.append(np.repeat(day_ts.to_datetime64(), n_need))
            inc_parts.append(np.full(n_need, p_inc, dtype=np.float32))
            pop_parts.append(np.full(n_need, pop_w, dtype=np.float32))
            ws_parts.append(np.full(n_need, shortfall_factor, dtype=np.float32))
            elig_parts.append(np.full(n_need, n_elig, dtype=np.int32))
        else:
            pool_strata = stratum_idx_arr[pool]
            avail_counts = np.bincount(pool_strata, minlength=len(ECOLOGICAL_STRATA))
            alloc = allocate_stratified_counts(avail_counts, n_need, shares_arr)
            # Restrict within-day N_d normalization to sampled strata so daily sum(w_sampling) == target_ratio * n_pos exactly
            sampled_mask = alloc > 0
            n_elig_sampled_strata = float(avail_counts[sampled_mask].sum())

            day_picks: list[np.ndarray] = []
            day_inc: list[np.ndarray] = []
            day_pop: list[np.ndarray] = []
            day_ws: list[np.ndarray] = []

            for s_i in range(len(ECOLOGICAL_STRATA)):
                k_s = int(alloc[s_i])
                if k_s == 0:
                    continue
                n_s = int(avail_counts[s_i])
                s_pool = pool[pool_strata == s_i]
                picked_s = s_pool if k_s == n_s else rng.choice(s_pool, size=k_s, replace=False)

                p_inc_s = float(k_s) / float(n_s)
                pop_w_s = float(n_s) / float(k_s)
                # Stratum de-biasing factor * shortfall factor
                stratum_debias = (float(n_s) / n_elig_sampled_strata) / (float(k_s) / float(n_need))
                w_s = stratum_debias * shortfall_factor

                day_picks.append(picked_s.astype(np.int32))
                day_inc.append(np.full(k_s, p_inc_s, dtype=np.float32))
                day_pop.append(np.full(k_s, pop_w_s, dtype=np.float32))
                day_ws.append(np.full(k_s, w_s, dtype=np.float32))

            ci_parts.append(np.concatenate(day_picks))
            date_parts.append(np.repeat(day_ts.to_datetime64(), n_need))
            inc_parts.append(np.concatenate(day_inc))
            pop_parts.append(np.concatenate(day_pop))
            ws_parts.append(np.concatenate(day_ws))
            elig_parts.append(np.full(n_need, n_elig, dtype=np.int32))

    all_ci = np.concatenate(ci_parts)
    neg_df = pd.DataFrame(
        {
            "cell_id": eligible_cells_df["cell_id"].iloc[all_ci].to_numpy(),
            "acq_date": pd.to_datetime(np.concatenate(date_parts)).tz_localize(None),
            "latitude": eligible_cells_df["latitude"].iloc[all_ci].to_numpy(dtype=np.float32),
            "longitude": eligible_cells_df["longitude"].iloc[all_ci].to_numpy(dtype=np.float32),
            TARGET_COL: np.int8(0),
            "stratum": eligible_cells_df["stratum"].iloc[all_ci].to_numpy(),
            "w_sampling": np.concatenate(ws_parts).astype(np.float32),
            "population_weight": np.concatenate(pop_parts).astype(np.float32),
            "inclusion_probability": np.concatenate(inc_parts).astype(np.float32),
            "eligible_background_count": np.concatenate(elig_parts).astype(np.int32),
        }
    )
    return neg_df


def estimate_training_memory_gb(
    n_train_rows: int,
    n_val_rows: int = 190254,
    n_features: int = 38,
) -> dict[str, float]:
    """Estimate peak training RSS and VRAM (GB) for pandas + float32 X + XGBoost matrix."""
    n_total = int(n_train_rows + n_val_rows)
    df_meta_gb = n_total * 48.0 / (1024**3)
    x_float32_gb = n_total * float(n_features) * 4.0 / (1024**3)
    # QuantileDMatrix stores uint8 histogram bins (~1.25-1.5 B/entry) + row metadata (~16 B/row)
    qdm_gb = n_total * (float(n_features) * 1.5 + 16.0) / (1024**3)
    # Standard DMatrix holds float32 CSR copy (~4.5 B/entry) + metadata (~24 B/row)
    dm_gb = n_total * (float(n_features) * 4.5 + 24.0) / (1024**3)
    base_runtime_gb = 0.35
    return {
        "n_train_plus_val_rows": int(n_total),
        "n_features": int(n_features),
        "est_x_float32_gb": round(x_float32_gb, 3),
        "est_quantile_dmatrix_gb": round(qdm_gb, 3),
        "est_standard_dmatrix_gb": round(dm_gb, 3),
        "est_peak_rss_quantile_dmatrix_gb": round(base_runtime_gb + df_meta_gb + x_float32_gb + qdm_gb, 3),
        "est_peak_rss_standard_dmatrix_gb": round(base_runtime_gb + df_meta_gb + x_float32_gb + dm_gb, 3),
        "est_peak_vram_quantile_dmatrix_gb": round(qdm_gb + 0.10, 3),
    }


def analyze_dcns_ratios(
    pos_train_df: pd.DataFrame,
    eligible_cells_df: pd.DataFrame,
    det_by_date: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]],
    month_to_idx: dict[str, int],
    evi_finite: np.ndarray,
    train_clim_finite: np.ndarray,
    n_lat: int,
    n_lon: int,
    ratios: tuple[int, ...] = (1, 2, 3, 5, 10),
    n_features: int = 38,
    val_rows: int = 190254,
    exclusion_cells: int = 1,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate 1:1, 1:2, 1:3, 1:5, 1:10 DCNS ratios on Train without fitting any model."""
    n_pos = int(len(pos_train_df))
    daily_pos = pos_train_df.groupby("acq_date", sort=True).size()
    n_fire_days = int(len(daily_pos))

    all_la = eligible_cells_df["lat_index"].to_numpy(dtype=np.int32)
    all_lo = eligible_cells_df["lon_index"].to_numpy(dtype=np.int32)
    cell_idx_map = {cid: i for i, cid in enumerate(eligible_cells_df["cell_id"])}

    # Precompute daily eligible pool sizes once
    daily_pools: dict[pd.Timestamp, np.ndarray] = {}
    for day in daily_pos.index:
        ts = pd.Timestamp(day)
        daily_pools[ts] = compute_daily_eligible_pool_indices(
            day=ts,
            all_la=all_la,
            all_lo=all_lo,
            n_lat=n_lat,
            n_lon=n_lon,
            month_to_idx=month_to_idx,
            evi_finite=evi_finite,
            train_clim_finite=train_clim_finite,
            det_by_date=det_by_date,
            exclusion_cells=exclusion_cells,
        )

    configs: list[tuple[int, str]] = [(r, "uniform") for r in ratios]
    configs.append((3, "stratified_ecological"))

    summaries: list[dict[str, Any]] = []
    for k, mode in configs:
        neg_df = sample_dcns_controls(
            pos_df=pos_train_df,
            eligible_cells_df=eligible_cells_df,
            det_by_date=det_by_date,
            month_to_idx=month_to_idx,
            evi_finite=evi_finite,
            train_clim_finite=train_clim_finite,
            n_lat=n_lat,
            n_lon=n_lon,
            target_ratio=k,
            mode=mode,
            exclusion_cells=exclusion_cells,
            seed=seed,
        )
        n_neg = int(len(neg_df))
        n_tot = n_pos + n_neg
        dup_keys = int(neg_df.duplicated(list(KEY_COLS)).sum())
        short_days = 0
        deficit = 0
        for day, n_p in daily_pos.items():
            need = int(k * n_p)
            avail = len(daily_pools[pd.Timestamp(day)])
            if avail < need:
                short_days += 1
                deficit += need - avail

        c_indices = neg_df["cell_id"].map(cell_idx_map).to_numpy(dtype=np.int32)
        repeats = np.bincount(c_indices, minlength=len(eligible_cells_df))
        strata_pct = (
            neg_df["stratum"].value_counts(normalize=True).mul(100.0).round(2).to_dict()
        )
        mem = estimate_training_memory_gb(n_tot, n_val_rows=val_rows, n_features=n_features)

        summaries.append(
            {
                "strategy_id": f"dcns_{mode}_1to{k}",
                "target_ratio": f"1:{k}",
                "mode": mode,
                "train_positives": n_pos,
                "train_controls": n_neg,
                "train_total_rows": n_tot,
                "effective_neg_per_pos": round(float(n_neg / n_pos), 4),
                "positive_share_pct": round(float(n_pos / n_tot * 100.0), 2),
                "target_controls_uncapped": int(k * n_pos),
                "shortfall_days": int(short_days),
                "total_fire_days": n_fire_days,
                "shortfall_deficit_rows": int(deficit),
                "shortfall_deficit_pct": round(float(deficit / max(k * n_pos, 1) * 100.0), 2),
                "unique_control_cells_covered": int((repeats > 0).sum()),
                "eligible_cell_pool_size": int(len(eligible_cells_df)),
                "cell_coverage_pct": round(float((repeats > 0).sum() / len(eligible_cells_df) * 100.0), 2),
                "median_control_days_per_cell": int(np.median(repeats)),
                "max_control_days_per_cell": int(repeats.max()),
                "duplicate_keys": dup_keys,
                "w_sampling_min": round(float(neg_df["w_sampling"].min()), 4),
                "w_sampling_median": round(float(neg_df["w_sampling"].median()), 4),
                "w_sampling_p95": round(float(np.percentile(neg_df["w_sampling"], 95)), 4),
                "w_sampling_max": round(float(neg_df["w_sampling"].max()), 4),
                "stratum_shares_pct": {s: float(strata_pct.get(s, 0.0)) for s in ECOLOGICAL_STRATA},
                "memory_estimate": mem,
                "within_3_5gb_rss_budget": bool(mem["est_peak_rss_quantile_dmatrix_gb"] <= 3.5),
            }
        )
        del neg_df
        gc.collect()

    return summaries


def build_background_eval_dataset(
    pos_test_df: pd.DataFrame,
    eligible_cells_df: pd.DataFrame,
    det_by_date: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]],
    month_to_idx: dict[str, int],
    evi_finite: np.ndarray,
    train_clim_finite: np.ndarray,
    n_lat: int,
    n_lon: int,
    start_date: str = "2024-01-01",
    end_date: str = "2025-12-31",
    controls_per_day: int = 500,
    exclusion_cells: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Build representative prevalence-aware 2024-2025 background evaluation dataset.

    Samples `controls_per_day` eligible non-excluded mainland-India controls on EVERY calendar
    day (including zero-fire monsoon days) using proportional ecological stratification, combined
    with all eligible 2024-2025 positives. Horvitz-Thompson evaluation weights `w_eval`
    (`N_{d,s} / n_{d,s}`) reconstruct the exact 2024-2025 India cell-day fire prevalence.
    """
    all_la = eligible_cells_df["lat_index"].to_numpy(dtype=np.int32)
    all_lo = eligible_cells_df["lon_index"].to_numpy(dtype=np.int32)
    stratum_idx_arr = eligible_cells_df["stratum_idx"].to_numpy(dtype=np.int32)
    rng = np.random.default_rng(seed + 2024)

    all_days = pd.date_range(start_date, end_date, freq="D")
    ci_parts: list[np.ndarray] = []
    date_parts: list[np.ndarray] = []
    inc_parts: list[np.ndarray] = []
    pop_parts: list[np.ndarray] = []
    elig_parts: list[np.ndarray] = []

    for day_ts in all_days:
        pool = compute_daily_eligible_pool_indices(
            day=day_ts,
            all_la=all_la,
            all_lo=all_lo,
            n_lat=n_lat,
            n_lon=n_lon,
            month_to_idx=month_to_idx,
            evi_finite=evi_finite,
            train_clim_finite=train_clim_finite,
            det_by_date=det_by_date,
            exclusion_cells=exclusion_cells,
        )
        n_elig = len(pool)
        n_need = min(int(controls_per_day), n_elig)
        pool_strata = stratum_idx_arr[pool]
        avail_counts = np.bincount(pool_strata, minlength=len(ECOLOGICAL_STRATA))
        # Proportional ecological allocation across eligible background strata on day d
        prop_shares = avail_counts.astype(np.float64) / float(n_elig)
        alloc = allocate_stratified_counts(avail_counts, n_need, prop_shares)

        for s_i in range(len(ECOLOGICAL_STRATA)):
            k_s = int(alloc[s_i])
            if k_s == 0:
                continue
            n_s = int(avail_counts[s_i])
            s_pool = pool[pool_strata == s_i]
            picked_s = s_pool if k_s == n_s else rng.choice(s_pool, size=k_s, replace=False)
            p_inc_s = float(k_s) / float(n_s)
            pop_w_s = float(n_s) / float(k_s)
            ci_parts.append(picked_s.astype(np.int32))
            date_parts.append(np.repeat(day_ts.to_datetime64(), k_s))
            inc_parts.append(np.full(k_s, p_inc_s, dtype=np.float32))
            pop_parts.append(np.full(k_s, pop_w_s, dtype=np.float32))
            elig_parts.append(np.full(k_s, n_elig, dtype=np.int32))

    all_ci = np.concatenate(ci_parts)
    pop_w_arr = np.concatenate(pop_parts).astype(np.float32)
    neg_df = pd.DataFrame(
        {
            "cell_id": eligible_cells_df["cell_id"].iloc[all_ci].to_numpy(),
            "acq_date": pd.to_datetime(np.concatenate(date_parts)).tz_localize(None),
            "latitude": eligible_cells_df["latitude"].iloc[all_ci].to_numpy(dtype=np.float32),
            "longitude": eligible_cells_df["longitude"].iloc[all_ci].to_numpy(dtype=np.float32),
            TARGET_COL: np.int8(0),
            "split": "test",
            "dataset_regime": "prevalence_background",
            "stratum": eligible_cells_df["stratum"].iloc[all_ci].to_numpy(),
            "w_eval": pop_w_arr,
            "population_weight": pop_w_arr,
            "inclusion_probability": np.concatenate(inc_parts).astype(np.float32),
            "eligible_background_count": np.concatenate(elig_parts).astype(np.int32),
        }
    )

    cell_stratum_map = dict(zip(eligible_cells_df["cell_id"], eligible_cells_df["stratum"]))
    pos_out = pd.DataFrame(
        {
            "cell_id": pos_test_df["cell_id"].astype(str).to_numpy(),
            "acq_date": pd.to_datetime(pos_test_df["acq_date"]).dt.normalize().to_numpy(),
            "latitude": pos_test_df["latitude"].to_numpy(dtype=np.float32),
            "longitude": pos_test_df["longitude"].to_numpy(dtype=np.float32),
            TARGET_COL: np.int8(1),
            "split": "test",
            "dataset_regime": "prevalence_background",
            "stratum": pos_test_df["cell_id"].astype(str).map(cell_stratum_map).to_numpy(),
            "w_eval": np.ones(len(pos_test_df), dtype=np.float32),
            "population_weight": np.ones(len(pos_test_df), dtype=np.float32),
            "inclusion_probability": np.ones(len(pos_test_df), dtype=np.float32),
            "eligible_background_count": np.zeros(len(pos_test_df), dtype=np.int32),
        }
    )

    bg_df = (
        pd.concat([pos_out, neg_df], ignore_index=True)
        .sort_values(["acq_date", "cell_id"])
        .reset_index(drop=True)
    )
    bg_df = normalize_keys_df(bg_df)
    validate_key_integrity(bg_df, expected_grid_id=GRID_ID, require_target=True)
    return bg_df


def combine_positives_and_controls(
    pos_df: pd.DataFrame,
    neg_df: pd.DataFrame,
    eligible_cells_df: pd.DataFrame,
    split_name: str,
) -> pd.DataFrame:
    """Combine eligible positives and sampled DCNS controls into a canonical keyed DataFrame."""
    cell_stratum_map = dict(zip(eligible_cells_df["cell_id"], eligible_cells_df["stratum"]))
    pos_part = pd.DataFrame(
        {
            "cell_id": pos_df["cell_id"].astype(str).to_numpy(),
            "acq_date": pd.to_datetime(pos_df["acq_date"]).dt.normalize().to_numpy(),
            "latitude": pos_df["latitude"].to_numpy(dtype=np.float32),
            "longitude": pos_df["longitude"].to_numpy(dtype=np.float32),
            TARGET_COL: np.int8(1),
            "split": str(split_name),
            "stratum": pos_df["cell_id"].astype(str).map(cell_stratum_map).to_numpy(),
            "w_sampling": np.ones(len(pos_df), dtype=np.float32),
            "population_weight": np.ones(len(pos_df), dtype=np.float32),
            "inclusion_probability": np.ones(len(pos_df), dtype=np.float32),
            "eligible_background_count": np.zeros(len(pos_df), dtype=np.int32),
            "class_weight": np.ones(len(pos_df), dtype=np.float32),
        }
    )
    neg_part = neg_df.copy()
    neg_part["split"] = str(split_name)
    neg_part["class_weight"] = np.float32(1.0)
    cols = list(pos_part.columns)
    combined = (
        pd.concat([pos_part[cols], neg_part[cols]], ignore_index=True)
        .sort_values(["acq_date", "cell_id"])
        .reset_index(drop=True)
    )
    combined = normalize_keys_df(combined)
    validate_key_integrity(combined, expected_grid_id=GRID_ID, require_target=True)
    return combined
