"""Research V5 strictly causal environmental feature engineering and materialization.

Builds compact float32 WeatherGrid caches (`data/v5/feature_cube_v5.npz`,
`data/v5/cell_static_v5.parquet`) and provides deterministic, zero-NaN feature
materialization (`materialize_features`) and eligibility checks
(`get_eligible_feature_mask`) for any `(cell_id, acq_date)` observation keys.

Design rules:
- Strictly causal timestamps: weather <= D-1, MODIS EVI M-1 & M-2, prior fire
  history in [D-W, D-2], and EVI climatology strictly from Train M-1 months
  (2018-01..2022-11).
- Windowed per-cell SRTM terrain reads via `rasterio.windows.from_bounds`
  (never loads the full 37749 x 36242 raster into RAM).
- Year-by-year ERA5 NetCDF extraction with explicit `gc.collect()`.
- Raw `latitude` and `longitude` are excluded from `principal_features`.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
import yaml
from rasterio.warp import transform as rio_transform
from rasterio.windows import Window, from_bounds

from src.data.grid import WeatherGrid
from src.feature_contract import LAND_COVER_CODES
from src.features.shared_features import (
    compute_relative_humidity_from_dewpoint,
    compute_scalar_wind,
    compute_vpd_kpa,
)
from src.v5.contract import (
    DEFAULT_WORLDCOVER_ERA5_PATH,
    GRID_ID,
    KEY_COLS,
    SPLIT_BOUNDARIES,
    TARGET_COL,
    build_india_land_mask,
    normalize_keys_df,
)

DEFAULT_FEATURES_CONFIG_PATH = Path("research_v5/configs/features.yaml")
DEFAULT_FEATURE_CUBE_PATH = Path("data/v5/feature_cube_v5.npz")
DEFAULT_CELL_STATIC_PATH = Path("data/v5/cell_static_v5.parquet")
DEFAULT_FEATURES_PARQUET_PATH = Path("data/v5/features_v5.parquet")

DEFAULT_ERA5_DIR = Path("data/raw/era5")
DEFAULT_EVI_CUBE_PATH = Path("data/v2/evi_monthly_cube.npz")
DEFAULT_EVI_2017_12_TIF = Path("wildfire-downloads/evi/gee_monthly/2017_12/MOD13A3_061_2017_12.tif")
DEFAULT_SRTM_PATH = Path("data/raw/srtm_india.tif")
DEFAULT_FIRMS_2018_PATH = Path("data/raw/fire_archive_SV-C2_761772.csv")
DEFAULT_DATASET_V5_CLEAN_PATH = Path("data/v5/dataset_v5_clean.parquet")

# Candidate environmental feature pool (38 causal features before train-only pruning)
LANDCOVER_NONWATER_COLS: tuple[str, ...] = tuple(
    col for code, col in LAND_COVER_CODES.items() if code != 80
)

CANDIDATE_FEATURE_COLS: list[str] = [
    # Calendar seasonality
    "month_sin",
    "month_cos",
    # Antecedent precipitation proxy (3-snapshot 06+12+15 UTC ERA5 tp, <= D-1)
    "precip_1d_proxy_mm",
    "precip_7d_proxy_mm",
    "precip_30d_proxy_mm",
    "consecutive_dry_days_proxy",
    # Temperature & diurnal dynamics (<= D-1)
    "temp_c_d1",
    "temp_diurnal_range_d1",
    "temp_mean_7d",
    "temp_max_30d",
    # Moisture, VPD, wind & surface pressure (<= D-1)
    "rh_pct_d1",
    "vpd_kpa_d1",
    "vpd_mean_7d",
    "vpd_max_14d",
    "wind_speed_d1",
    "wind_mean_7d",
    "vpd_wind_d1",
    "surface_pressure_hpa_d1",
    # Vegetation (M-1, M-2, Train-only climatology anomaly)
    "evi_m1",
    "evi_delta_m1_m2",
    "evi_anom_m1",
    # Terrain (windowed SRTM 90m per 0.25-deg ERA5 cell)
    "elevation_m",
    "elevation_std_m",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    # ESA WorldCover 2021 non-water land cover (lc_water excluded)
    *LANDCOVER_NONWATER_COLS,
    # Fixed-window causal prior fire history ([acq_date - W, acq_date - 2d])
    "prior_fire_count_30d",
    "prior_fire_count_365d",
]

# Weather arrays stored in feature_cube_v5.npz indexed by (weather_date_idx, cell_idx)
CUBE_WEATHER_KEYS: tuple[str, ...] = (
    "precip_1d_proxy_mm",
    "precip_7d_proxy_mm",
    "precip_30d_proxy_mm",
    "consecutive_dry_days_proxy",
    "temp_c_d1",
    "temp_diurnal_range_d1",
    "temp_mean_7d",
    "temp_max_30d",
    "rh_pct_d1",
    "vpd_kpa_d1",
    "vpd_mean_7d",
    "vpd_max_14d",
    "wind_speed_d1",
    "wind_mean_7d",
    "surface_pressure_hpa_d1",
)

CDD_CAP_DAYS = 90
CDD_DRY_THRESHOLD_MM = 1.0


def get_feature_names(config_path: Path | str = DEFAULT_FEATURES_CONFIG_PATH) -> list[str]:
    """Return the exact ordered list of V5 principal feature column names from `features.yaml`."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Features config not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    principal = cfg.get("principal_features")
    if not principal:
        raise ValueError(f"No `principal_features` found in {path}")
    names: list[str] = []
    for item in principal:
        if isinstance(item, dict):
            names.append(str(item["name"]))
        else:
            names.append(str(item))
    if "latitude" in names or "longitude" in names:
        raise ValueError("Raw latitude/longitude must not appear in principal_features")
    return names


def _compute_srtm_cell_terrain(
    srtm_path: Path,
    lats: np.ndarray,
    lons: np.ndarray,
    half_cell_deg: float = 0.125,
) -> dict[str, np.ndarray]:
    """Compute per-cell terrain stats strictly via `rasterio.windows.from_bounds`."""
    n = len(lats)
    elev_mean = np.full(n, np.nan, dtype=np.float32)
    elev_std = np.full(n, np.nan, dtype=np.float32)
    slope_deg = np.full(n, np.nan, dtype=np.float32)
    aspect_sin = np.full(n, np.nan, dtype=np.float32)
    aspect_cos = np.full(n, np.nan, dtype=np.float32)

    with rasterio.open(srtm_path) as src:
        res_deg = abs(float(src.transform.a))
        dy_m = res_deg * 111320.0
        full_win = Window(0, 0, src.width, src.height)

        for i, (lat, lon) in enumerate(zip(lats.tolist(), lons.tolist())):
            win = from_bounds(
                lon - half_cell_deg,
                lat - half_cell_deg,
                lon + half_cell_deg,
                lat + half_cell_deg,
                src.transform,
            ).intersection(full_win)
            if win.width < 2 or win.height < 2:
                continue
            arr = src.read(1, window=win).astype(np.float32)
            valid = np.isfinite(arr) & (arr > -500.0) & (arr < 9000.0)
            if not valid.any():
                continue

            v_vals = arr[valid]
            mean_val = float(np.mean(v_vals))
            elev_mean[i] = np.float32(mean_val)
            elev_std[i] = np.float32(np.std(v_vals))

            # Fill rare invalid pixels locally with cell mean before finite-difference gradient
            if not valid.all():
                arr = np.where(valid, arr, np.float32(mean_val))

            dx_m = max(res_deg * 111320.0 * float(np.cos(np.radians(lat))), 1.0)
            dz_drow, dz_dcol = np.gradient(arr.astype(np.float64), dy_m, dx_m)
            # Raster rows increase southward, so dz/dy (north-up) = -dz_drow
            dz_dy = -dz_drow
            dz_dx = dz_dcol

            grad_mag = np.hypot(dz_dx, dz_dy)
            slp = np.degrees(np.arctan(grad_mag))
            slope_deg[i] = np.float32(np.mean(slp))

            # Downslope azimuth: direction of steepest descent (-dz_dx, -dz_dy), clockwise from North
            # Circular mean weighted by gradient magnitude so flat pixels do not dominate noise
            weights = grad_mag
            w_sum = float(np.sum(weights))
            if w_sum > 1e-9:
                # sin(azimuth) = -dz_dx / grad_mag, cos(azimuth) = -dz_dy / grad_mag
                aspect_sin[i] = np.float32(np.sum(-dz_dx) / w_sum)
                aspect_cos[i] = np.float32(np.sum(-dz_dy) / w_sum)
            else:
                aspect_sin[i] = np.float32(0.0)
                aspect_cos[i] = np.float32(0.0)

    return {
        "elevation_m": elev_mean,
        "elevation_std_m": elev_std,
        "slope_deg": slope_deg,
        "aspect_sin": aspect_sin,
        "aspect_cos": aspect_cos,
    }


def build_cell_static_v5(
    worldcover_path: Path | str = DEFAULT_WORLDCOVER_ERA5_PATH,
    srtm_path: Path | str = DEFAULT_SRTM_PATH,
    out_path: Path | str = DEFAULT_CELL_STATIC_PATH,
) -> pd.DataFrame:
    """Build static cell terrain + WorldCover table for all 4,694 mainland-India non-water cells."""
    wc = pd.read_parquet(worldcover_path)
    mask = build_india_land_mask(wc, require_non_water=True, require_finite_elevation=False)
    elig = wc.loc[mask].copy().reset_index(drop=True)

    parts = elig["cell_id"].astype(str).str.split(":", expand=True)
    elig["lat_index"] = parts[1].astype(np.int32)
    elig["lon_index"] = parts[2].astype(np.int32)
    elig = elig.sort_values(["lat_index", "lon_index"]).reset_index(drop=True)
    elig["latitude"] = elig["latitude"].astype(np.float32)
    elig["longitude"] = elig["longitude"].astype(np.float32)

    terrain = _compute_srtm_cell_terrain(
        Path(srtm_path),
        elig["latitude"].to_numpy(dtype=np.float64),
        elig["longitude"].to_numpy(dtype=np.float64),
    )
    for col, vals in terrain.items():
        elig[col] = vals.astype(np.float32)

    # One-hot encode WorldCover 2021 non-water classes (lc_water=80 is strictly 0 across all rows)
    raw_codes = elig["raw_lc_code"].to_numpy(dtype=np.int32)
    for code, col in LAND_COVER_CODES.items():
        if code == 80:
            continue
        elig[col] = (raw_codes == code).astype(np.float32)

    elig["raw_lc_code"] = raw_codes.astype(np.int32)
    elig["lc_covered"] = elig["lc_covered"].astype(bool)

    cols = [
        "cell_id",
        "lat_index",
        "lon_index",
        "latitude",
        "longitude",
        "raw_lc_code",
        "lc_covered",
        "elevation_m",
        "elevation_std_m",
        "slope_deg",
        "aspect_sin",
        "aspect_cos",
        *LANDCOVER_NONWATER_COLS,
    ]
    out_df = elig[cols].copy()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_p, index=False)
    gc.collect()
    return out_df


def _sample_sinusoidal_evi_tif(
    tif_path: Path, lons: np.ndarray, lats: np.ndarray
) -> np.ndarray:
    """Sample MOD13A3.061 sinusoidal GEE GeoTIFF at ERA5 cell centers in [-0.2, 1.0] units."""
    with rasterio.open(tif_path) as src:
        xs, ys = rio_transform("EPSG:4326", src.crs, lons.tolist(), lats.tolist())
        nodata = src.nodata
        vals = np.empty(len(lons), dtype=np.float32)
        for idx, sample in enumerate(src.sample(list(zip(xs, ys)), indexes=1)):
            v = float(sample[0])
            if nodata is not None and v == float(nodata):
                vals[idx] = np.nan
            else:
                vals[idx] = np.float32(v * 0.0001)
    vals[(vals < -0.2) | (vals > 1.0)] = np.nan
    return vals


def _build_evi_arrays(
    static_df: pd.DataFrame,
    evi_cube_path: Path,
    evi_2017_12_tif: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(months_str, evi_elig [M, N], evi_train_clim [12, N])` in float32."""
    npz = np.load(evi_cube_path, allow_pickle=False)
    cube_months = [str(m) for m in npz["months"].tolist()]
    li = static_df["lat_index"].to_numpy(dtype=np.int32)
    lo = static_df["lon_index"].to_numpy(dtype=np.int32)
    evi_sub = npz["evi_cube"][:, li, lo].astype(np.float32)
    npz.close()

    if evi_2017_12_tif.exists():
        evi_1712 = _sample_sinusoidal_evi_tif(
            evi_2017_12_tif,
            static_df["longitude"].to_numpy(dtype=np.float64),
            static_df["latitude"].to_numpy(dtype=np.float64),
        )[None, :]
        all_months = np.array(["2017-12"] + cube_months, dtype="<U7")
        evi_all = np.concatenate([evi_1712, evi_sub], axis=0).astype(np.float32)
    else:
        all_months = np.array(cube_months, dtype="<U7")
        evi_all = evi_sub

    # Strict train-only cell-calendar-month climatology from M-1 months of train split (2018-01..2022-11)
    periods = pd.PeriodIndex(all_months, freq="M")
    train_m1_mask = (periods >= pd.Period("2018-01", freq="M")) & (
        periods <= pd.Period("2022-11", freq="M")
    )
    train_evi = evi_all[train_m1_mask]
    train_periods = periods[train_m1_mask]

    n_cells = len(static_df)
    evi_train_clim = np.full((12, n_cells), np.nan, dtype=np.float32)
    for cal_m in range(1, 13):
        sel = train_periods.month == cal_m
        if sel.any():
            block = train_evi[sel]
            valid_counts = np.isfinite(block).sum(axis=0)
            sums = np.nansum(block, axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                evi_train_clim[cal_m - 1] = np.where(
                    valid_counts > 0, sums / np.maximum(valid_counts, 1), np.nan
                ).astype(np.float32)

    return all_months, evi_all, evi_train_clim


def _build_prior_fire_history(
    static_df: pd.DataFrame,
    weather_dates: np.ndarray,
    dataset_v5_clean_path: Path,
    firms_2018_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal `prior_fire_count_30d` & `prior_fire_count_365d` indexed by `end_date = D-2`.

    For an observation on date D, looking up index `end_date = D - 2d` returns the sum of
    distinct SNPP fire-detection days in:
      - 30d window:  [D - 30d, D - 2d] (29 days inclusive: [end_idx - 28 .. end_idx])
      - 365d window: [D - 365d, D - 2d] (364 days inclusive: [end_idx - 363 .. end_idx])
    """
    n_days = len(weather_dates)
    n_cells = len(static_df)
    cell_to_idx = pd.Series(np.arange(n_cells, dtype=np.int32), index=static_df["cell_id"])
    date_to_idx = pd.Series(np.arange(n_days, dtype=np.int32), index=pd.to_datetime(weather_dates))

    fire_grid = np.zeros((n_days, n_cells), dtype=np.uint8)

    # 1. Retained positives from dataset_v5_clean.parquet (2018-02-01..2025-12-31)
    d5_pos = pd.read_parquet(
        dataset_v5_clean_path,
        columns=["cell_id", "acq_date", TARGET_COL],
        filters=[(TARGET_COL, "==", 1)],
    )
    d5_pos["acq_date"] = pd.to_datetime(d5_pos["acq_date"]).dt.normalize()
    ci = d5_pos["cell_id"].map(cell_to_idx).to_numpy()
    di = d5_pos["acq_date"].map(date_to_idx).to_numpy()
    valid = np.isfinite(ci) & np.isfinite(di)
    fire_grid[di[valid].astype(np.int32), ci[valid].astype(np.int32)] = 1
    del d5_pos

    # 2. Pre-Feb 2018 SNPP detections (2018-01-01..2018-01-31) from retained FIRMS archive
    if firms_2018_path.exists():
        # Obtain WeatherGrid axes from one ERA5 file
        with xr.open_dataset(DEFAULT_ERA5_DIR / "era5_2018_instant.nc", engine="netcdf4") as ds:
            grid = WeatherGrid(ds["latitude"].values, ds["longitude"].values)
        assert grid.grid_id == GRID_ID

        jan = pd.read_csv(
            firms_2018_path,
            usecols=["latitude", "longitude", "acq_date", "confidence", "frp"],
            low_memory=False,
        )
        jan.columns = [c.lower() for c in jan.columns]
        jan["acq_date"] = pd.to_datetime(jan["acq_date"], errors="coerce").dt.normalize()
        jan = jan.loc[
            (jan["acq_date"] >= pd.Timestamp("2018-01-01"))
            & (jan["acq_date"] <= pd.Timestamp("2018-01-31"))
        ].copy()
        jan["confidence"] = jan["confidence"].astype(str).str.lower()
        jan["frp"] = pd.to_numeric(jan["frp"], errors="coerce")
        jan = jan.loc[
            jan["confidence"].isin({"n", "h", "nominal", "high"}) & (jan["frp"] >= 1.0)
        ]
        if len(jan) > 0:
            mapped = grid.map_points(jan["latitude"].to_numpy(), jan["longitude"].to_numpy())
            jan["cell_id"] = mapped["cell_id"].to_numpy()
            jan = jan.loc[mapped["grid_valid"].to_numpy()].drop_duplicates(["cell_id", "acq_date"])
            j_ci = jan["cell_id"].map(cell_to_idx).to_numpy()
            j_di = jan["acq_date"].map(date_to_idx).to_numpy()
            j_ok = np.isfinite(j_ci) & np.isfinite(j_di)
            fire_grid[j_di[j_ok].astype(np.int32), j_ci[j_ok].astype(np.int32)] = 1
        del jan

    # Cumulative prefix sum with 1 zero-padded leading row for O(1) exact window counts
    csum = np.zeros((n_days + 1, n_cells), dtype=np.int32)
    np.cumsum(fire_grid, axis=0, dtype=np.int32, out=csum[1:])
    del fire_grid

    def _window_sum(span_days: int) -> np.ndarray:
        idx_end = np.arange(1, n_days + 1, dtype=np.int32)
        idx_start = np.maximum(0, idx_end - span_days)
        return (csum[idx_end] - csum[idx_start]).astype(np.uint16)

    # [D-30, D-2] = 29 days inclusive ending at D-2; [D-365, D-2] = 364 days inclusive ending at D-2
    prior_30d = _window_sum(29)
    prior_365d = _window_sum(364)
    del csum
    gc.collect()
    return prior_30d, prior_365d


def _rolling_sum_axis0(arr: np.ndarray, window: int) -> np.ndarray:
    """Inclusive trailing rolling sum over axis 0 using float64 accumulator, output float32."""
    n = arr.shape[0]
    csum = np.zeros((n + 1, arr.shape[1]), dtype=np.float64)
    np.cumsum(arr, axis=0, dtype=np.float64, out=csum[1:])
    idx_end = np.arange(1, n + 1, dtype=np.int32)
    idx_start = np.maximum(0, idx_end - window)
    return (csum[idx_end] - csum[idx_start]).astype(np.float32)


def _rolling_mean_axis0(arr: np.ndarray, window: int) -> np.ndarray:
    """Inclusive trailing rolling mean over axis 0 using available warm-up days near start."""
    n = arr.shape[0]
    csum = np.zeros((n + 1, arr.shape[1]), dtype=np.float64)
    np.cumsum(arr, axis=0, dtype=np.float64, out=csum[1:])
    idx_end = np.arange(1, n + 1, dtype=np.int32)
    idx_start = np.maximum(0, idx_end - window)
    counts = (idx_end - idx_start)[:, None].astype(np.float64)
    return ((csum[idx_end] - csum[idx_start]) / counts).astype(np.float32)


def _rolling_max_axis0(arr: np.ndarray, window: int) -> np.ndarray:
    """Inclusive trailing rolling max over axis 0 over `[max(0, t - window + 1) .. t]` in float32."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    return (
        pd.DataFrame(arr)
        .rolling(window=window, min_periods=1)
        .max()
        .to_numpy(dtype=np.float32)
    )


def build_feature_cube_v5(
    static_df: pd.DataFrame | None = None,
    static_path: Path | str = DEFAULT_CELL_STATIC_PATH,
    era5_dir: Path | str = DEFAULT_ERA5_DIR,
    evi_cube_path: Path | str = DEFAULT_EVI_CUBE_PATH,
    evi_2017_12_tif: Path | str = DEFAULT_EVI_2017_12_TIF,
    dataset_v5_clean_path: Path | str = DEFAULT_DATASET_V5_CLEAN_PATH,
    firms_2018_path: Path | str = DEFAULT_FIRMS_2018_PATH,
    out_path: Path | str = DEFAULT_FEATURE_CUBE_PATH,
    years: Sequence[int] = tuple(range(2018, 2026)),
) -> Path:
    """Build compact float32 WeatherGrid cache `data/v5/feature_cube_v5.npz` year-by-year."""
    if static_df is None:
        static_df = pd.read_parquet(static_path)

    li = static_df["lat_index"].to_numpy(dtype=np.int32)
    lo = static_df["lon_index"].to_numpy(dtype=np.int32)
    era5_dir_p = Path(era5_dir)

    base_grid: WeatherGrid | None = None
    weather_dates_list: list[np.ndarray] = []
    tp_proxy_list: list[np.ndarray] = []
    t06_list: list[np.ndarray] = []
    t12_list: list[np.ndarray] = []
    t15_list: list[np.ndarray] = []
    td12_list: list[np.ndarray] = []
    u12_list: list[np.ndarray] = []
    v12_list: list[np.ndarray] = []
    sp12_list: list[np.ndarray] = []

    for yr in years:
        inst_path = era5_dir_p / f"era5_{yr}_instant.nc"
        acc_path = era5_dir_p / f"era5_{yr}_accum.nc"
        with xr.open_dataset(inst_path, engine="netcdf4") as ds_i, xr.open_dataset(
            acc_path, engine="netcdf4"
        ) as ds_a:
            if base_grid is None:
                base_grid = WeatherGrid(ds_i["latitude"].values, ds_i["longitude"].values)
                if base_grid.grid_id != GRID_ID:
                    raise ValueError(f"Unexpected ERA5 grid_id: {base_grid.grid_id} != {GRID_ID}")
            else:
                base_grid.assert_axes(ds_i["latitude"].values, ds_i["longitude"].values)
            base_grid.assert_axes(ds_a["latitude"].values, ds_a["longitude"].values)

            ds_is = ds_i.sortby(["latitude", "longitude"])
            ds_as = ds_a.sortby(["latitude", "longitude"])

            ti = pd.to_datetime(ds_is["valid_time"].values)
            ta = pd.to_datetime(ds_as["valid_time"].values)
            if not (ti == ta).all():
                raise ValueError(f"ERA5 instant vs accum timestamps mismatch in year {yr}")

            m06 = ti.hour == 6
            m12 = ti.hour == 12
            m15 = ti.hour == 15
            d06 = ti[m06].normalize()
            d12 = ti[m12].normalize()
            d15 = ti[m15].normalize()
            if not ((d06 == d12).all() and (d12 == d15).all()):
                raise ValueError(f"ERA5 06/12/15 UTC dates misaligned in year {yr}")

            weather_dates_list.append(d12.strftime("%Y-%m-%d").to_numpy())

            # Extract only the 4,694 eligible cells immediately to keep peak RSS well below 1.5 GB
            t06_list.append((ds_is["t2m"].isel(valid_time=m06).values[:, li, lo] - 273.15).astype(np.float32))
            t12_arr = (ds_is["t2m"].isel(valid_time=m12).values[:, li, lo] - 273.15).astype(np.float32)
            t12_list.append(t12_arr)
            t15_list.append((ds_is["t2m"].isel(valid_time=m15).values[:, li, lo] - 273.15).astype(np.float32))
            td12_list.append((ds_is["d2m"].isel(valid_time=m12).values[:, li, lo] - 273.15).astype(np.float32))
            u12_list.append(ds_is["u10"].isel(valid_time=m12).values[:, li, lo].astype(np.float32))
            v12_list.append(ds_is["v10"].isel(valid_time=m12).values[:, li, lo].astype(np.float32))
            sp12_list.append((ds_is["sp"].isel(valid_time=m12).values[:, li, lo] / 100.0).astype(np.float32))

            tp06 = ds_as["tp"].isel(valid_time=m06).values[:, li, lo].astype(np.float32)
            tp12 = ds_as["tp"].isel(valid_time=m12).values[:, li, lo].astype(np.float32)
            tp15 = ds_as["tp"].isel(valid_time=m15).values[:, li, lo].astype(np.float32)
            tp_mm = np.maximum(tp06 + tp12 + tp15, np.float32(0.0)) * np.float32(1000.0)
            tp_proxy_list.append(tp_mm.astype(np.float32))

        gc.collect()

    weather_dates = np.concatenate(weather_dates_list, axis=0).astype("<U10")
    tp_proxy = np.concatenate(tp_proxy_list, axis=0)
    t06 = np.concatenate(t06_list, axis=0)
    t12 = np.concatenate(t12_list, axis=0)
    t15 = np.concatenate(t15_list, axis=0)
    td12 = np.concatenate(td12_list, axis=0)
    u12 = np.concatenate(u12_list, axis=0)
    v12 = np.concatenate(v12_list, axis=0)
    sp12 = np.concatenate(sp12_list, axis=0)
    del weather_dates_list, tp_proxy_list, t06_list, t12_list, t15_list, td12_list, u12_list, v12_list, sp12_list
    gc.collect()

    rh12 = compute_relative_humidity_from_dewpoint(t12, td12)
    wind12 = compute_scalar_wind(u12, v12)
    vpd12 = compute_vpd_kpa(t12, rh12)
    tdr = (t15 - t06).astype(np.float32)
    del td12, t06, t15, u12, v12
    gc.collect()

    precip_7d = _rolling_sum_axis0(tp_proxy, 7)
    precip_30d = _rolling_sum_axis0(tp_proxy, 30)

    # Consecutive dry days proxy (tp_proxy < 1.0 mm), capped at 90 days
    n_days, n_cells = tp_proxy.shape
    cdd = np.zeros((n_days, n_cells), dtype=np.float32)
    dry = tp_proxy < np.float32(CDD_DRY_THRESHOLD_MM)
    streak = np.zeros(n_cells, dtype=np.int16)
    for t in range(n_days):
        streak = np.where(dry[t], np.minimum(streak + 1, CDD_CAP_DAYS), 0)
        cdd[t] = streak.astype(np.float32)
    del dry, streak

    temp_mean_7d = _rolling_mean_axis0(t12, 7)
    temp_max_30d = _rolling_max_axis0(t12, 30)
    vpd_mean_7d = _rolling_mean_axis0(vpd12, 7)
    vpd_max_14d = _rolling_max_axis0(vpd12, 14)
    wind_mean_7d = _rolling_mean_axis0(wind12, 7)

    evi_months, evi_all, evi_train_clim = _build_evi_arrays(
        static_df, Path(evi_cube_path), Path(evi_2017_12_tif)
    )
    prior_30d, prior_365d = _build_prior_fire_history(
        static_df,
        weather_dates,
        Path(dataset_v5_clean_path),
        Path(firms_2018_path),
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        cell_ids=static_df["cell_id"].to_numpy(dtype="<U24"),
        weather_dates=weather_dates,
        evi_months=evi_months,
        evi_all=evi_all,
        evi_train_clim=evi_train_clim,
        prior_fire_count_30d=prior_30d,
        prior_fire_count_365d=prior_365d,
        precip_1d_proxy_mm=tp_proxy,
        precip_7d_proxy_mm=precip_7d,
        precip_30d_proxy_mm=precip_30d,
        consecutive_dry_days_proxy=cdd,
        temp_c_d1=t12,
        temp_diurnal_range_d1=tdr,
        temp_mean_7d=temp_mean_7d,
        temp_max_30d=temp_max_30d,
        rh_pct_d1=rh12,
        vpd_kpa_d1=vpd12,
        vpd_mean_7d=vpd_mean_7d,
        vpd_max_14d=vpd_max_14d,
        wind_speed_d1=wind12,
        wind_mean_7d=wind_mean_7d,
        surface_pressure_hpa_d1=sp12,
    )
    gc.collect()
    return out_p


def _resolve_cells_and_dates(
    cells_df: pd.DataFrame | Sequence[str],
    dates: pd.Series | np.ndarray | Sequence[Any] | Any = None,
) -> tuple[np.ndarray, pd.DatetimeIndex, pd.Index | None]:
    """Normalize `(cells_df, dates)` inputs for `get_eligible_feature_mask`."""
    idx: pd.Index | None = None
    if isinstance(cells_df, pd.DataFrame):
        if "cell_id" not in cells_df.columns:
            raise ValueError("cells_df DataFrame must contain `cell_id` column")
        cell_ids = cells_df["cell_id"].astype(str).to_numpy()
        idx = cells_df.index
        if dates is None:
            if "acq_date" not in cells_df.columns:
                raise ValueError("`dates` must be supplied if `acq_date` is not in cells_df")
            dates = cells_df["acq_date"]
    else:
        cell_ids = np.asarray(list(cells_df) if not isinstance(cells_df, (np.ndarray, pd.Series)) else cells_df, dtype=str)

    if np.ndim(dates) == 0:
        dt_scalar = pd.Timestamp(dates).normalize()
        dt_index = pd.DatetimeIndex(np.repeat(dt_scalar.to_datetime64(), len(cell_ids)))
    else:
        dt_series = pd.to_datetime(dates, errors="raise")
        if isinstance(dt_series, pd.Series):
            if getattr(dt_series.dt, "tz", None) is not None:
                dt_series = dt_series.dt.tz_convert("UTC").dt.tz_localize(None)
            dt_index = pd.DatetimeIndex(dt_series.dt.normalize())
        else:
            if getattr(dt_series, "tz", None) is not None:
                dt_series = dt_series.tz_convert("UTC").tz_localize(None)
            dt_index = dt_series.normalize()
    if len(dt_index) != len(cell_ids):
        raise ValueError(f"Length mismatch between cells ({len(cell_ids)}) and dates ({len(dt_index)})")
    return cell_ids, dt_index, idx


def _build_lookup_indices(
    cell_ids: np.ndarray,
    dt_index: pd.DatetimeIndex,
    cube_cell_ids: np.ndarray,
    weather_dates: np.ndarray,
    evi_months: np.ndarray,
) -> dict[str, np.ndarray]:
    """Map `(cell_id, acq_date)` to causal cube indices (`D-1`, `D-2`, `M-1`, `M-2`, `cal_m1`)."""
    cell_index = pd.Index(cube_cell_ids.astype(str))
    c_idx = cell_index.get_indexer(cell_ids.astype(str)).astype(np.int32)

    w_index = pd.Index(weather_dates.astype(str))
    d_m1_str = (dt_index - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    d_m2_str = (dt_index - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    d1_idx = w_index.get_indexer(d_m1_str).astype(np.int32)
    d2_idx = w_index.get_indexer(d_m2_str).astype(np.int32)

    m_index = pd.Index(evi_months.astype(str))
    p_dt = dt_index.to_period("M")
    m_m1_p = p_dt - 1
    m_m2_p = p_dt - 2
    m1_idx = m_index.get_indexer(m_m1_p.astype(str)).astype(np.int32)
    m2_idx = m_index.get_indexer(m_m2_p.astype(str)).astype(np.int32)
    cal_m1_idx = (m_m1_p.month - 1).to_numpy(dtype=np.int32)

    return {
        "c_idx": c_idx,
        "d1_idx": d1_idx,
        "d2_idx": d2_idx,
        "m1_idx": m1_idx,
        "m2_idx": m2_idx,
        "cal_m1_idx": cal_m1_idx,
    }


def get_eligible_feature_mask(
    cells_df: pd.DataFrame | Sequence[str],
    dates: pd.Series | np.ndarray | Sequence[Any] | Any = None,
    cube_path: Path | str = DEFAULT_FEATURE_CUBE_PATH,
    static_path: Path | str = DEFAULT_CELL_STATIC_PATH,
) -> np.ndarray:
    """Return boolean eligibility mask indicating finite causal V5 features for `(cell_id, acq_date)`."""
    cell_ids, dt_index, _ = _resolve_cells_and_dates(cells_df, dates)
    n = len(cell_ids)
    if n == 0:
        return np.zeros(0, dtype=bool)

    static_df = pd.read_parquet(
        static_path,
        columns=["cell_id", "elevation_m", "elevation_std_m", "slope_deg", "aspect_sin", "aspect_cos"],
    )
    static_finite = np.isfinite(
        static_df[["elevation_m", "elevation_std_m", "slope_deg", "aspect_sin", "aspect_cos"]].to_numpy(
            dtype=np.float32
        )
    ).all(axis=1)

    with np.load(cube_path, allow_pickle=False) as npz:
        cube_cell_ids = npz["cell_ids"]
        weather_dates = npz["weather_dates"]
        evi_months = npz["evi_months"]

        idx_map = _build_lookup_indices(cell_ids, dt_index, cube_cell_ids, weather_dates, evi_months)
        c_idx = idx_map["c_idx"]
        d1_idx = idx_map["d1_idx"]
        d2_idx = idx_map["d2_idx"]
        m1_idx = idx_map["m1_idx"]
        m2_idx = idx_map["m2_idx"]
        cal_m1_idx = idx_map["cal_m1_idx"]

        # Map static finiteness onto cube cell ordering if aligned
        if np.array_equal(static_df["cell_id"].astype(str).to_numpy(), cube_cell_ids.astype(str)):
            cell_static_ok = static_finite
        else:
            s_idx = pd.Index(static_df["cell_id"].astype(str)).get_indexer(cube_cell_ids.astype(str))
            cell_static_ok = np.where(s_idx >= 0, static_finite[np.maximum(s_idx, 0)], False)

        ok = (
            (c_idx >= 0)
            & (d1_idx >= 0)
            & (d2_idx >= 0)
            & (m1_idx >= 0)
            & (m2_idx >= 0)
        )
        ok[ok] &= cell_static_ok[c_idx[ok]]
        if not ok.any():
            return ok

        sel = np.flatnonzero(ok)
        cs = c_idx[sel]
        d1s = d1_idx[sel]
        m1s = m1_idx[sel]
        m2s = m2_idx[sel]
        cm1s = cal_m1_idx[sel]

        evi_all = npz["evi_all"]
        evi_clim = npz["evi_train_clim"]
        fin = (
            np.isfinite(evi_all[m1s, cs])
            & np.isfinite(evi_all[m2s, cs])
            & np.isfinite(evi_clim[cm1s, cs])
        )
        del evi_all, evi_clim

        # Checking D-1 base & widest rolling arrays guarantees all weather features are finite
        for w_key in ("precip_30d_proxy_mm", "temp_c_d1", "temp_diurnal_range_d1", "temp_max_30d", "vpd_kpa_d1", "wind_speed_d1", "surface_pressure_hpa_d1"):
            arr = npz[w_key]
            fin &= np.isfinite(arr[d1s, cs])
            del arr

        ok[sel] = fin
    return ok


def materialize_features(
    keys_df: pd.DataFrame,
    config_path: Path | str = DEFAULT_FEATURES_CONFIG_PATH,
    cube_path: Path | str = DEFAULT_FEATURE_CUBE_PATH,
    static_path: Path | str = DEFAULT_CELL_STATIC_PATH,
    feature_names: Sequence[str] | None = None,
    include_keys: bool = False,
) -> pd.DataFrame:
    """Deterministically materialize ordered `float32` V5 features for `(cell_id, acq_date)` keys."""
    norm = normalize_keys_df(keys_df[list(KEY_COLS)])
    ordered_cols = list(feature_names) if feature_names is not None else get_feature_names(config_path)

    n = len(norm)
    if n == 0:
        out = pd.DataFrame({c: np.empty(0, dtype=np.float32) for c in ordered_cols}, index=keys_df.index)
        if include_keys:
            out.insert(0, "acq_date", pd.to_datetime([], errors="coerce"))
            out.insert(0, "cell_id", pd.Series([], dtype=str))
        return out

    elig_mask = get_eligible_feature_mask(
        norm, dates=norm["acq_date"], cube_path=cube_path, static_path=static_path
    )
    if not elig_mask.all():
        n_bad = int((~elig_mask).sum())
        sample_bad = norm.loc[~elig_mask, list(KEY_COLS)].head(5).to_dict(orient="records")
        raise ValueError(
            f"{n_bad} / {n} requested rows are ineligible / have non-finite V5 features. "
            f"Filter with get_eligible_feature_mask() first. Sample: {sample_bad}"
        )

    cell_ids = norm["cell_id"].to_numpy()
    dt_index = pd.DatetimeIndex(norm["acq_date"])

    # Allocate output columns in float32 directly
    data: dict[str, np.ndarray] = {}

    static_df = pd.read_parquet(static_path)
    static_indexer = pd.Index(static_df["cell_id"].astype(str)).get_indexer(cell_ids)
    static_cols_needed = [c for c in ordered_cols if c in static_df.columns]
    for col in static_cols_needed:
        data[col] = static_df[col].to_numpy(dtype=np.float32)[static_indexer]
    del static_df, static_indexer

    months_num = dt_index.month.to_numpy(dtype=np.float64)
    if "month_sin" in ordered_cols:
        data["month_sin"] = np.sin(2.0 * np.pi * months_num / 12.0).astype(np.float32)
    if "month_cos" in ordered_cols:
        data["month_cos"] = np.cos(2.0 * np.pi * months_num / 12.0).astype(np.float32)

    with np.load(cube_path, allow_pickle=False) as npz:
        idx_map = _build_lookup_indices(
            cell_ids,
            dt_index,
            npz["cell_ids"],
            npz["weather_dates"],
            npz["evi_months"],
        )
        c_idx = idx_map["c_idx"]
        d1_idx = idx_map["d1_idx"]
        d2_idx = idx_map["d2_idx"]
        m1_idx = idx_map["m1_idx"]
        m2_idx = idx_map["m2_idx"]
        cal_m1_idx = idx_map["cal_m1_idx"]

        for col in ordered_cols:
            if col in data:
                continue
            if col in CUBE_WEATHER_KEYS:
                arr = npz[col]
                data[col] = arr[d1_idx, c_idx].astype(np.float32)
                del arr
            elif col in ("prior_fire_count_30d", "prior_fire_count_365d"):
                arr = npz[col]
                data[col] = arr[d2_idx, c_idx].astype(np.float32)
                del arr

        if "vpd_wind_d1" in ordered_cols:
            vpd_d1 = data.get("vpd_kpa_d1")
            if vpd_d1 is None:
                vpd_d1 = npz["vpd_kpa_d1"][d1_idx, c_idx].astype(np.float32)
            wind_d1 = data.get("wind_speed_d1")
            if wind_d1 is None:
                wind_d1 = npz["wind_speed_d1"][d1_idx, c_idx].astype(np.float32)
            data["vpd_wind_d1"] = (vpd_d1 * wind_d1).astype(np.float32)

        need_evi = any(c in ordered_cols for c in ("evi_m1", "evi_delta_m1_m2", "evi_anom_m1"))
        if need_evi:
            evi_all = npz["evi_all"]
            evi_m1 = evi_all[m1_idx, c_idx].astype(np.float32)
            if "evi_m1" in ordered_cols:
                data["evi_m1"] = evi_m1
            if "evi_delta_m1_m2" in ordered_cols:
                evi_m2 = evi_all[m2_idx, c_idx].astype(np.float32)
                data["evi_delta_m1_m2"] = (evi_m1 - evi_m2).astype(np.float32)
                del evi_m2
            if "evi_anom_m1" in ordered_cols:
                clim = npz["evi_train_clim"][cal_m1_idx, c_idx].astype(np.float32)
                data["evi_anom_m1"] = (evi_m1 - clim).astype(np.float32)
                del clim
            del evi_all

    out = pd.DataFrame({col: data[col] for col in ordered_cols}, index=keys_df.index)
    for col in ordered_cols:
        if out[col].dtype != np.float32:
            out[col] = out[col].astype(np.float32)

    if not np.isfinite(out[ordered_cols].to_numpy(dtype=np.float32)).all():
        raise ValueError("Non-finite values materialized unexpectedly!")

    if include_keys:
        out.insert(0, "acq_date", norm["acq_date"].to_numpy())
        out.insert(0, "cell_id", norm["cell_id"].to_numpy())

    return out


def audit_features_on_train(
    df_train_features: pd.DataFrame,
    acq_dates: pd.Series,
    feature_cols: Sequence[str],
    redundancy_threshold: float = 0.90,
) -> dict[str, Any]:
    """Audit missingness, distributions, Pearson/Spearman correlations strictly on Train split."""
    train_end = pd.Timestamp(SPLIT_BOUNDARIES["train"]["end"])
    train_start = pd.Timestamp(SPLIT_BOUNDARIES["train"]["start"])
    dt = pd.to_datetime(acq_dates)
    if (dt < train_start).any() or (dt > train_end).any():
        raise ValueError(
            "audit_features_on_train received non-train dates! Test/Val/Cal access is forbidden."
        )

    cols = list(feature_cols)
    mat = df_train_features[cols].to_numpy(dtype=np.float64)

    summary_rows = []
    for j, col in enumerate(cols):
        v = mat[:, j]
        fin = np.isfinite(v)
        n_miss = int((~fin).sum())
        vf = v[fin]
        summary_rows.append(
            {
                "feature": col,
                "n_rows": int(len(v)),
                "missing_count": n_miss,
                "missing_pct": round(100.0 * n_miss / max(len(v), 1), 6),
                "mean": float(np.mean(vf)) if len(vf) else float("nan"),
                "std": float(np.std(vf)) if len(vf) else float("nan"),
                "min": float(np.min(vf)) if len(vf) else float("nan"),
                "p05": float(np.percentile(vf, 5)) if len(vf) else float("nan"),
                "p50": float(np.percentile(vf, 50)) if len(vf) else float("nan"),
                "p95": float(np.percentile(vf, 95)) if len(vf) else float("nan"),
                "max": float(np.max(vf)) if len(vf) else float("nan"),
                "zero_variance": bool(len(vf) == 0 or np.std(vf) == 0.0),
            }
        )

    # Pearson correlation on full train matrix
    pearson_df = df_train_features[cols].corr(method="pearson")

    # Spearman correlation on deterministic stratified/strided 100k train subsample if large
    # (exact rank order over 741k rows is ~2s, or direct pandas corr on 200k evenly strided rows)
    step = max(1, len(df_train_features) // 200000)
    spearman_df = df_train_features.iloc[::step][cols].corr(method="spearman")

    high_corr_pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pr = float(pearson_df.iloc[i, j])
            sr = float(spearman_df.iloc[i, j])
            if np.isfinite(pr) and (abs(pr) > redundancy_threshold or (np.isfinite(sr) and abs(sr) > redundancy_threshold)):
                high_corr_pairs.append(
                    {
                        "feature_a": cols[i],
                        "feature_b": cols[j],
                        "pearson_r": round(pr, 4),
                        "spearman_rho": round(sr, 4),
                    }
                )
    high_corr_pairs.sort(key=lambda d: max(abs(d["pearson_r"]), abs(d["spearman_rho"])), reverse=True)

    return {
        "train_rows": int(len(df_train_features)),
        "train_date_min": str(dt.min().date()),
        "train_date_max": str(dt.max().date()),
        "feature_stats": summary_rows,
        "high_corr_pairs": high_corr_pairs,
    }
