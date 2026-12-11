"""Build the unified, leakage-free Stage 1 dataset and spatial grid for v2.

Why this script exists:
- Replaces the legacy build_training_data.py + extract_real_features.py pair.
- Uses one consistent SNPP SV-C2 FIRMS archive (2018-2025) by combining the
  retained 2018-2023 file with the 2024-2025 files in wildfire-downloads/.
- Fixes the broken 1-tile WorldCover VRT by building a 17-tile v2 VRT.
- Samples exact 1:1 date-conditional background controls AFTER eligibility checks
  so every date and split keeps an exact 50/50 balance (fixes R04).
- Also builds a Random-Uniform (RU) training control set for R08 and pulls
  WILDFIRE_WEB reserve metadata directly without copying files.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from loguru import logger

from src.config_v2 import ensure_output_dirs, load_config
from src.data.grid import WeatherGrid
from src.data.nasa_firms import _vectorised_landmass_filter
from src.data.reserves import inventory_reserve_imagery, map_reserves_to_era5_cells
from src.feature_contract import FEATURE_COLS, LAND_COVER_CODES, TARGET_COL, WEIGHT_COL
from src.features.shared_features import (
    add_shared_weather_and_time_features,
    compute_relative_humidity_from_dewpoint,
    compute_scalar_wind,
    compute_vpd_kpa,
    encode_worldcover_one_hot,
)


def build_worldcover_vrt_v2(tiles_dir: Path, vrt_path: Path) -> dict:
    """Create a georeferenced VRT covering all retained WorldCover tiles."""
    paths = sorted(tiles_dir.glob("esa_landcover_india-*.tif"))
    if not paths:
        raise FileNotFoundError(f"No WorldCover tiles found in {tiles_dir}")

    tiles = []
    for path in paths:
        with rasterio.open(path) as src:
            if src.crs is None or src.count != 1 or src.transform.b or src.transform.d:
                raise ValueError(f"Unsupported tile geometry: {path}")
            tiles.append((path, src.crs, src.transform, src.width, src.height, src.dtypes[0], src.nodata, src.bounds))

    _, crs, transform, _, _, dtype, nodata, _ = tiles[0]
    left = min(t[-1].left for t in tiles)
    top = max(t[-1].top for t in tiles)
    right = max(t[-1].right for t in tiles)
    bottom = min(t[-1].bottom for t in tiles)
    width = round((right - left) / transform.a)
    height = round((bottom - top) / transform.e)
    types = {"uint8": "Byte", "uint16": "UInt16", "int16": "Int16", "float32": "Float32"}
    output_nodata = nodata if nodata is not None else 0

    parts = [
        f'<VRTDataset rasterXSize="{width}" rasterYSize="{height}">',
        f"<SRS>{escape(crs.to_wkt())}</SRS>",
        f"<GeoTransform>{left}, {transform.a}, 0, {top}, 0, {transform.e}</GeoTransform>",
        f'<VRTRasterBand dataType="{types[dtype]}" band="1"><NoDataValue>{output_nodata}</NoDataValue>',
    ]
    for path, _, t, w, h, _, tile_nodata, _ in tiles:
        x_off = round((t.c - left) / transform.a)
        y_off = round((t.f - top) / transform.e)
        source_nodata = f"<NODATA>{tile_nodata}</NODATA>" if tile_nodata is not None else ""
        parts.append(
            f'<ComplexSource><SourceFilename relativeToVRT="0">{escape(str(path.resolve()))}</SourceFilename>'
            f'<SourceBand>1</SourceBand><SrcRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/>'
            f'<DstRect xOff="{x_off}" yOff="{y_off}" xSize="{w}" ySize="{h}"/>{source_nodata}</ComplexSource>'
        )
    parts.append("</VRTRasterBand></VRTDataset>")
    vrt_path.write_text("\n".join(parts), encoding="utf-8")
    return {
        "vrt_path": str(vrt_path),
        "tile_count": len(tiles),
        "bounds": [left, bottom, right, top],
    }


def _sample_raster_points(raster_path: Path, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Sample a raster at (lon, lat) points, returning NaN where masked or outside bounds."""
    coords = list(zip(lons.tolist(), lats.tolist()))
    with rasterio.open(raster_path) as src:
        vals = []
        b = src.bounds
        for (x, y), arr in zip(coords, src.sample(coords, masked=True)):
            inside = (b.left <= x < b.right) and (b.bottom < y <= b.top)
            if inside and not np.ma.is_masked(arr[0]):
                vals.append(float(arr[0]))
            else:
                vals.append(np.nan)
    return np.asarray(vals, dtype=np.float32)


def load_era5_weather_cube(
    era5_dir: Path, years: list[int], hour_utc: int
) -> tuple[WeatherGrid, dict[str, int], dict[str, np.ndarray]]:
    """Load daily 12:00 UTC ERA5 instant snapshots (2018-2025) into float32 cubes."""
    logger.info(f"Loading ERA5 instant snapshots for years {years[0]}-{years[-1]} at {hour_utc:02d}:00 UTC...")
    base_grid: WeatherGrid | None = None
    day_to_idx: dict[str, int] = {}
    t2m_list, d2m_list, u10_list, v10_list = [], [], [], []
    idx_counter = 0

    for year in years:
        path = era5_dir / f"era5_{year}_instant.nc"
        if not path.exists():
            raise FileNotFoundError(f"Missing ERA5 archive: {path}")
        with xr.open_dataset(path, engine="netcdf4") as ds:
            if base_grid is None:
                base_grid = WeatherGrid(ds["latitude"].values, ds["longitude"].values)
            else:
                base_grid.assert_axes(ds["latitude"].values, ds["longitude"].values)

            # Sort spatial axes to match WeatherGrid canonical ordering
            ds_sorted = ds.sortby(["latitude", "longitude"])
            times = pd.to_datetime(ds_sorted["valid_time"].values)
            mask = times.hour == hour_utc
            sub = ds_sorted.isel(valid_time=mask)
            sub_dates = pd.to_datetime(sub["valid_time"].values).strftime("%Y-%m-%d")

            for d_str in sub_dates:
                day_to_idx[d_str] = idx_counter
                idx_counter += 1

            t2m_list.append(sub["t2m"].values.astype(np.float32))
            d2m_list.append(sub["d2m"].values.astype(np.float32))
            u10_list.append(sub["u10"].values.astype(np.float32))
            v10_list.append(sub["v10"].values.astype(np.float32))

    assert base_grid is not None
    t2m = np.concatenate(t2m_list, axis=0) - np.float32(273.15)
    d2m = np.concatenate(d2m_list, axis=0) - np.float32(273.15)
    u10 = np.concatenate(u10_list, axis=0)
    v10 = np.concatenate(v10_list, axis=0)

    rh = compute_relative_humidity_from_dewpoint(t2m, d2m)
    wind = compute_scalar_wind(u10, v10)
    vpd = compute_vpd_kpa(t2m, rh)

    cube = {
        "temp": t2m,
        "humidity": rh,
        "wind": wind,
        "vpd": vpd,
    }
    logger.info(f"ERA5 cube ready: {len(day_to_idx)} days, grid {len(base_grid.lat)}x{len(base_grid.lon)}")
    return base_grid, day_to_idx, cube


def build_evi_monthly_cube(
    evi_dir: Path, grid: WeatherGrid, cache_path: Path | None = None
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Pre-sample MODIS MOD13A3.061 EVI onto all ERA5 grid coordinates for every month."""
    import netCDF4
    import cftime

    if cache_path and cache_path.exists():
        npz = np.load(cache_path, allow_pickle=False)
        months = npz["months"].tolist()
        evi_cube = npz["evi_cube"]
        month_to_idx = {str(m): i for i, m in enumerate(months)}
        logger.info(f"Loaded cached MODIS EVI cube: {evi_cube.shape} from {cache_path}")
        return month_to_idx, evi_cube, evi_cube[-1]

    nc_files = sorted(evi_dir.glob("*.nc"))
    if not nc_files:
        raise FileNotFoundError(f"No EVI NetCDF files found in {evi_dir}")

    all_entries: list[tuple[str, np.ndarray]] = []
    logger.info(f"Pre-extracting MODIS EVI on WeatherGrid from {len(nc_files)} NetCDF files (chunked)...")

    for nc_path in nc_files:
        with netCDF4.Dataset(nc_path) as nc:
            lat_name = "lat" if "lat" in nc.variables else "latitude"
            lon_name = "lon" if "lon" in nc.variables else "longitude"
            evi_lat = np.asarray(nc.variables[lat_name][:], dtype=np.float64)
            evi_lon = np.asarray(nc.variables[lon_name][:], dtype=np.float64)

            lat_idx = np.abs(evi_lat[:, None] - grid.lat[None, :]).argmin(axis=0)
            lon_idx = np.abs(evi_lon[:, None] - grid.lon[None, :]).argmin(axis=0)
            grid_ix = np.ix_(lat_idx, lon_idx)

            tvar = nc.variables["time"]
            raw_dates = cftime.num2date(tvar[:], units=tvar.units, calendar=getattr(tvar, "calendar", "standard"))
            ym_list = [f"{d.year:04d}-{d.month:02d}" for d in raw_dates]

            var = nc.variables["_1_km_monthly_EVI"]
            var.set_auto_maskandscale(True)
            chunk_t = 4
            n_t = len(ym_list)
            for t0 in range(0, n_t, chunk_t):
                t1 = min(t0 + chunk_t, n_t)
                # Read one 4-month HDF5 chunk at once so zlib blocks are decompressed only once
                block = np.ma.filled(var[t0:t1, :, :], np.nan).astype(np.float32)
                for offset in range(t1 - t0):
                    sub = block[offset][grid_ix]
                    if np.isfinite(sub).any() and np.nanmax(sub) > 2.0:
                        sub = sub / np.float32(10000.0)
                    sub[(sub < -0.2) | (sub > 1.0)] = np.nan
                    all_entries.append((ym_list[t0 + offset], np.round(sub, 4)))

    all_entries.sort(key=lambda item: item[0])
    months = [item[0] for item in all_entries]
    evi_cube = np.stack([item[1] for item in all_entries], axis=0)
    month_to_idx = {ym: i for i, ym in enumerate(months)}
    if cache_path:
        np.savez_compressed(cache_path, months=np.array(months), evi_cube=evi_cube)
    logger.info(f"MODIS EVI cube ready: {len(months)} months ({months[0]} -> {months[-1]})")
    return month_to_idx, evi_cube, evi_cube[-1]


def build_web_spatial_cache(
    cfg: dict, grid: WeatherGrid, vrt_path: Path, latest_evi: np.ndarray
) -> Path:
    """Build unified 0.1-deg spatial feature cache for both FastAPI web servers."""
    srtm_path: Path = cfg["paths"]["srtm_path"]
    out_path: Path = cfg["paths"]["data_v2_dir"] / "india_spatial_grid_v2.parquet"

    lats = np.round(np.arange(8.0, 37.55, 0.1), 2)
    lons = np.round(np.arange(68.1, 97.45, 0.1), 2)
    xx, yy = np.meshgrid(lons, lats)
    df = pd.DataFrame({"latitude": yy.ravel(), "longitude": xx.ravel()})
    df = df.loc[_vectorised_landmass_filter(df)].reset_index(drop=True)

    mapped = grid.map_points(df["latitude"], df["longitude"])
    df["cell_id"] = mapped["cell_id"]
    df["lat_index"] = mapped["lat_index"]
    df["lon_index"] = mapped["lon_index"]

    df["elevation_m"] = _sample_raster_points(srtm_path, df["longitude"].to_numpy(), df["latitude"].to_numpy())
    wc_grid_cache = cfg["paths"]["data_v2_dir"] / "worldcover_2021_grid_v2.parquet"
    if wc_grid_cache.exists():
        wc_df = pd.read_parquet(wc_grid_cache, columns=["latitude", "longitude", "raw_lc_code"])
        wc_lookup = {
            (round(float(la), 2), round(float(lo), 2)): float(c)
            for la, lo, c in zip(wc_df["latitude"], wc_df["longitude"], wc_df["raw_lc_code"])
            if int(c) > 0
        }
        raw_lc = np.array(
            [
                wc_lookup.get((round(float(la), 2), round(float(lo), 2)), np.nan)
                for la, lo in zip(df["latitude"], df["longitude"])
            ],
            dtype=np.float32,
        )
        logger.info(f"Loaded 100% WorldCover 2021 grid cache from {wc_grid_cache}")
    else:
        raw_lc = _sample_raster_points(vrt_path, df["longitude"].to_numpy(), df["latitude"].to_numpy())
    encoded_lc, lc_covered = encode_worldcover_one_hot(raw_lc, allow_unknown=True)
    for col, arr in encoded_lc.items():
        df[col] = arr
    df["lc_covered"] = lc_covered
    df["evi"] = latest_evi[df["lat_index"].to_numpy(), df["lon_index"].to_numpy()]

    # Drop rows with missing elevation or EVI (ocean edges) so live serving stays finite
    valid = np.isfinite(df["elevation_m"]) & np.isfinite(df["evi"])
    df = df.loc[valid].drop(columns=["lat_index", "lon_index"]).reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    logger.info(f"Saved unified web spatial cache: {out_path} ({len(df):,} cells)")
    return out_path


def load_and_audit_firms(cfg: dict, grid: WeatherGrid) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load 2018-2025 SNPP FIRMS archives, track every filter count, and deduplicate."""
    sources = cfg["paths"]["firms_sources"]
    start_date = pd.Timestamp(cfg["data_build"]["start_date"])
    end_date = pd.Timestamp(cfg["data_build"]["end_date"])
    valid_conf = set(cfg["data_build"]["min_confidence"])
    min_frp = float(cfg["data_build"]["min_frp_mw"])

    audit = {"sources": [], "totals": {}}
    frames = []
    for src in sources:
        p = Path(src["path"])
        if not p.exists():
            raise FileNotFoundError(f"FIRMS source missing: {p}")
        df = pd.read_csv(p, low_memory=False)
        df.columns = [c.lower() for c in df.columns]
        raw_n = len(df)
        df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce").dt.normalize()
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df["frp"] = pd.to_numeric(df["frp"], errors="coerce")
        df = df.dropna(subset=["latitude", "longitude", "acq_date"])

        date_mask = df["acq_date"].between(start_date, end_date)
        df = df.loc[date_mask]
        date_n = len(df)

        land_mask = _vectorised_landmass_filter(df)
        df = df.loc[land_mask].copy()
        land_n = len(df)

        df["source_label"] = src["label"]
        audit["sources"].append(
            {
                "label": src["label"],
                "path": str(p),
                "raw_rows": raw_n,
                "after_date_window": date_n,
                "after_india_landmass": land_n,
            }
        )
        frames.append(df)

    all_land = pd.concat(frames, ignore_index=True)
    mapped_all = grid.map_points(all_land["latitude"], all_land["longitude"])
    all_land["cell_id"] = mapped_all["cell_id"]
    all_land["lat_index"] = mapped_all["lat_index"]
    all_land["lon_index"] = mapped_all["lon_index"]
    all_land = all_land.loc[mapped_all["grid_valid"]].copy()

    # Keep all landmass detections (even low-conf/FRP) so background sampling excludes them
    all_detection_keys = all_land[["cell_id", "acq_date", "lat_index", "lon_index"]].drop_duplicates(
        ["cell_id", "acq_date"]
    ).reset_index(drop=True)

    # Apply confidence + FRP quality filter
    conf_mask = all_land["confidence"].astype(str).str.lower().isin(valid_conf)
    after_conf = all_land.loc[conf_mask]
    frp_mask = after_conf["frp"] >= min_frp
    filtered = after_conf.loc[frp_mask].copy()

    # Deduplicate to one canonical (cell_id, acq_date) fire event record
    filtered["cell_lat"] = grid.lat[filtered["lat_index"].to_numpy()]
    filtered["cell_lon"] = grid.lon[filtered["lon_index"].to_numpy()]
    pos_cells = (
        filtered.groupby(["cell_id", "acq_date"], as_index=False)
        .agg(
            latitude=("cell_lat", "first"),
            longitude=("cell_lon", "first"),
            lat_index=("lat_index", "first"),
            lon_index=("lon_index", "first"),
            detection_count=("frp", "size"),
            frp_mean=("frp", "mean"),
            frp_max=("frp", "max"),
            source_labels=("source_label", lambda s: "|".join(sorted(set(s)))),
        )
    )
    pos_cells[TARGET_COL] = np.int8(1)

    audit["totals"] = {
        "combined_landmass_detections": int(len(all_land)),
        "all_detection_cell_days_for_exclusion": int(len(all_detection_keys)),
        "after_confidence_filter": int(len(after_conf)),
        "after_frp_filter": int(len(filtered)),
        "unique_positive_cell_days": int(len(pos_cells)),
        "distinct_fire_dates": int(pos_cells["acq_date"].nunique()),
        "distinct_fire_cells": int(pos_cells["cell_id"].nunique()),
    }
    logger.info(f"FIRMS audit totals: {audit['totals']}")
    return pos_cells, all_detection_keys, audit


def main(config_path: Path | None = None) -> None:
    t0 = time.time()
    cfg = load_config(config_path)
    ensure_output_dirs(cfg)
    seed = int(cfg["project"]["random_seed"])
    data_v2_dir: Path = cfg["paths"]["data_v2_dir"]
    results_v2_dir: Path = cfg["paths"]["results_v2_dir"]

    logger.add(cfg["paths"]["logs_dir"] / "build_dataset_v2.log", rotation="20 MB", level="INFO")
    logger.info("Starting unified v2 dataset build...")

    # 1. Inventory WILDFIRE_WEB portal reserves directly (no copies)
    reserve_inv = inventory_reserve_imagery(cfg)
    (results_v2_dir / "reserves_summary.json").write_text(json.dumps(reserve_inv, indent=2), encoding="utf-8")
    reserve_rows = []
    for rid, r in reserve_inv.items():
        wc = r.get("worldcover_samples") or {}
        reserve_rows.append(
            {
                "reserve_id": rid,
                "name": r["name"],
                "state": r["state"],
                "utm_epsg": r["utm_epsg"],
                "area_ha_utm": r["area_ha_utm"],
                "raster_years": ",".join(str(x["year"]) for x in r["rasters"]),
                "wc_sample_count": wc.get("total_samples", 0),
                "window_note": r["reported_window_note"],
            }
        )
    pd.DataFrame(reserve_rows).to_csv(results_v2_dir / "reserves_summary.csv", index=False)

    # 2. Build 17-tile WorldCover VRT in data/v2
    vrt_path = data_v2_dir / "esa_landcover_india_v2.vrt"
    vrt_meta = build_worldcover_vrt_v2(cfg["paths"]["worldcover_tiles_dir"], vrt_path)

    # 3. Load ERA5 2018-2025 weather cube and WeatherGrid
    years = list(range(2018, 2026))
    grid, day_to_idx, era5_cube = load_era5_weather_cube(
        cfg["paths"]["era5_dir"], years, int(cfg["data_build"]["era5_hour_utc"])
    )

    # Save reserve -> ERA5 cell map
    reserve_cell_map = map_reserves_to_era5_cells(cfg, grid)
    reserve_cell_map.to_parquet(data_v2_dir / "reserve_era5_cells.parquet", index=False)

    # 4. Extract static SRTM + WorldCover onto canonical WeatherGrid landmass cells
    cells = grid.cells()
    land_mask = _vectorised_landmass_filter(cells)
    land_cells = cells.loc[land_mask].copy().reset_index(drop=True)
    land_cells["elevation_m"] = _sample_raster_points(
        cfg["paths"]["srtm_path"], land_cells["longitude"].to_numpy(), land_cells["latitude"].to_numpy()
    )
    wc_era5_cache = data_v2_dir / "worldcover_2021_era5_v2.parquet"
    if wc_era5_cache.exists():
        wc_era5 = pd.read_parquet(wc_era5_cache, columns=["cell_id", "raw_lc_code"])
        wc_map = {
            cid: (float(code) if int(code) > 0 else np.nan)
            for cid, code in zip(wc_era5["cell_id"], wc_era5["raw_lc_code"])
        }
        raw_lc = np.array([wc_map.get(cid, np.nan) for cid in land_cells["cell_id"]], dtype=np.float32)
        logger.info(f"Loaded 100% WorldCover 2021 ERA5 cell cache from {wc_era5_cache}")
    else:
        raw_lc = _sample_raster_points(
            vrt_path, land_cells["longitude"].to_numpy(), land_cells["latitude"].to_numpy()
        )
    encoded_lc, lc_covered = encode_worldcover_one_hot(
        raw_lc, allow_unknown=bool(cfg["data_build"]["allow_uncovered_worldcover"])
    )
    for col, arr in encoded_lc.items():
        land_cells[col] = arr
    land_cells["lc_covered"] = lc_covered
    # Require valid elevation
    land_cells = land_cells.loc[np.isfinite(land_cells["elevation_m"])].reset_index(drop=True)

    # 5. Pre-extract MODIS EVI cube (96 months x 119 x 117)
    month_to_idx, evi_cube, latest_evi = build_evi_monthly_cube(
        cfg["paths"]["evi_dir"], grid, cache_path=data_v2_dir / "evi_monthly_cube.npz"
    )

    # Build 0.1-deg spatial cache for both web servers
    web_cache_path = build_web_spatial_cache(cfg, grid, vrt_path, latest_evi)

    # 6. Load and audit SNPP FIRMS positives (2018-02-01 to 2025-12-31)
    pos_cells, all_det_keys, firms_audit = load_and_audit_firms(cfg, grid)

    # Map valid static cells into a fast lookup table keyed by cell_id
    cell_static = land_cells.set_index("cell_id", drop=False)
    valid_cell_set = set(cell_static.index)

    # Filter positives to eligible cells with finite D-1 ERA5 and M-1 EVI
    pos_cells = pos_cells.loc[pos_cells["cell_id"].isin(valid_cell_set)].copy()
    pos_dates = pd.to_datetime(pos_cells["acq_date"])
    pos_d_minus_1 = (pos_dates - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    pos_m_minus_1 = (pos_dates.dt.to_period("M") - 1).astype(str)

    pos_d_idx = pos_d_minus_1.map(day_to_idx)
    pos_m_idx = pos_m_minus_1.map(month_to_idx)
    time_ok = pos_d_idx.notna() & pos_m_idx.notna()
    pos_cells = pos_cells.loc[time_ok].copy()
    d_idx_arr = pos_d_idx.loc[time_ok].to_numpy(dtype=np.int32)
    m_idx_arr = pos_m_idx.loc[time_ok].to_numpy(dtype=np.int32)
    li_arr = pos_cells["lat_index"].to_numpy(dtype=np.int32)
    lo_arr = pos_cells["lon_index"].to_numpy(dtype=np.int32)

    pos_evi = evi_cube[m_idx_arr, li_arr, lo_arr]
    pos_temp = era5_cube["temp"][d_idx_arr, li_arr, lo_arr]
    pos_hum = era5_cube["humidity"][d_idx_arr, li_arr, lo_arr]
    pos_wind = era5_cube["wind"][d_idx_arr, li_arr, lo_arr]
    pos_vpd = era5_cube["vpd"][d_idx_arr, li_arr, lo_arr]

    feat_ok = (
        np.isfinite(pos_evi)
        & np.isfinite(pos_temp)
        & np.isfinite(pos_hum)
        & np.isfinite(pos_wind)
        & np.isfinite(pos_vpd)
    )
    dropped_pos_evi_era5 = int((~feat_ok).sum())
    pos_cells = pos_cells.loc[feat_ok].reset_index(drop=True)
    pos_cells["evi"] = pos_evi[feat_ok]
    pos_cells["temp"] = pos_temp[feat_ok]
    pos_cells["humidity"] = pos_hum[feat_ok]
    pos_cells["wind"] = pos_wind[feat_ok]
    pos_cells["vpd"] = pos_vpd[feat_ok]

    # Attach static elevation and WorldCover columns
    static_cols = ["elevation_m", "lc_covered"] + list(LAND_COVER_CODES.values())
    pos_static = cell_static.loc[pos_cells["cell_id"], static_cols].reset_index(drop=True)
    for col in static_cols:
        pos_cells[col] = pos_static[col].to_numpy()

    # 7. Sample EXACT 1:1 Date-Conditional Negatives per date (after eligibility checks)
    logger.info("Sampling exact 1:1 date-conditional background controls...")
    rng = np.random.default_rng(seed)
    excl = int(cfg["data_build"]["exclusion_cells"])

    all_cell_lat_idx = land_cells["lat_index"].to_numpy(dtype=np.int32)
    all_cell_lon_idx = land_cells["lon_index"].to_numpy(dtype=np.int32)

    # Pre-group all raw detection keys by date for fast spatial exclusion lookup
    det_by_date = {
        dt: (grp["lat_index"].to_numpy(dtype=np.int32), grp["lon_index"].to_numpy(dtype=np.int32))
        for dt, grp in all_det_keys.groupby("acq_date")
    }

    pos_cells = pos_cells.sort_values(["acq_date", "cell_id"]).reset_index(drop=True)
    pos_cells["pair_id"] = np.arange(len(pos_cells), dtype=np.int64)
    pos_cells["inclusion_probability"] = np.float32(1.0)
    pos_cells[WEIGHT_COL] = np.float32(1.0)
    pos_cells["eligible_background_count"] = np.int32(0)

    n_lat_grid = len(grid.lat)
    n_lon_grid = len(grid.lon)
    neg_ci_list = []
    neg_day_list = []
    neg_pair_list = []
    neg_inc_list = []
    neg_elig_list = []
    neg_evi_list = []
    neg_t_list = []
    neg_h_list = []
    neg_w_list = []
    neg_v_list = []

    for day, grp in pos_cells.groupby("acq_date", sort=True):
        d_prev = (day - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        m_prev = (day.to_period("M") - 1).strftime("%Y-%m")
        d_i = day_to_idx[d_prev]
        m_i = month_to_idx[m_prev]

        evi_vals = evi_cube[m_i, all_cell_lat_idx, all_cell_lon_idx]
        t_vals = era5_cube["temp"][d_i, all_cell_lat_idx, all_cell_lon_idx]
        h_vals = era5_cube["humidity"][d_i, all_cell_lat_idx, all_cell_lon_idx]
        w_vals = era5_cube["wind"][d_i, all_cell_lat_idx, all_cell_lon_idx]
        v_vals = era5_cube["vpd"][d_i, all_cell_lat_idx, all_cell_lon_idx]
        eligible = np.isfinite(evi_vals) & np.isfinite(t_vals) & np.isfinite(h_vals) & np.isfinite(w_vals) & np.isfinite(v_vals)

        if day in det_by_date:
            # Fast O(1) 2D grid exclusion mask instead of per-detection full-grid scan
            grid_ok = np.ones((n_lat_grid, n_lon_grid), dtype=bool)
            d_lats, d_lons = det_by_date[day]
            for dy in range(-excl, excl + 1):
                for dx in range(-excl, excl + 1):
                    yy = np.clip(d_lats + dy, 0, n_lat_grid - 1)
                    xx = np.clip(d_lons + dx, 0, n_lon_grid - 1)
                    grid_ok[yy, xx] = False
            eligible &= grid_ok[all_cell_lat_idx, all_cell_lon_idx]

        avail_idx = np.flatnonzero(eligible)
        n_need = len(grp)
        if len(avail_idx) < n_need:
            raise ValueError(f"{day}: only {len(avail_idx)} eligible background cells for {n_need} positives")

        chosen_pos = rng.choice(avail_idx, size=n_need, replace=False)
        inc_prob = np.float32(n_need / len(avail_idx))
        neg_ci_list.append(chosen_pos.astype(np.int32))
        neg_day_list.append(np.repeat(day, n_need))
        neg_pair_list.append(grp["pair_id"].to_numpy())
        neg_inc_list.append(np.full(n_need, inc_prob, dtype=np.float32))
        neg_elig_list.append(np.full(n_need, len(avail_idx), dtype=np.int32))
        neg_evi_list.append(evi_vals[chosen_pos])
        neg_t_list.append(t_vals[chosen_pos])
        neg_h_list.append(h_vals[chosen_pos])
        neg_w_list.append(w_vals[chosen_pos])
        neg_v_list.append(v_vals[chosen_pos])

    all_neg_ci = np.concatenate(neg_ci_list)
    neg_cells = land_cells.iloc[all_neg_ci][["cell_id", "latitude", "longitude", "lat_index", "lon_index", *static_cols]].reset_index(drop=True)
    neg_cells["acq_date"] = pd.to_datetime(np.concatenate(neg_day_list))
    neg_cells[TARGET_COL] = np.int8(0)
    neg_cells["pair_id"] = np.concatenate(neg_pair_list)
    neg_cells["detection_count"] = np.int32(0)
    neg_cells["frp_mean"] = np.float32(0.0)
    neg_cells["frp_max"] = np.float32(0.0)
    neg_cells["source_labels"] = "DCNS_CONTROL"
    inc_arr = np.concatenate(neg_inc_list)
    neg_cells["inclusion_probability"] = inc_arr
    neg_cells[WEIGHT_COL] = (1.0 / inc_arr).astype(np.float32)
    neg_cells["eligible_background_count"] = np.concatenate(neg_elig_list)
    neg_cells["evi"] = np.concatenate(neg_evi_list)
    neg_cells["temp"] = np.concatenate(neg_t_list)
    neg_cells["humidity"] = np.concatenate(neg_h_list)
    neg_cells["wind"] = np.concatenate(neg_w_list)
    neg_cells["vpd"] = np.concatenate(neg_v_list)

    # Combine positives + exact 1:1 controls and compute shared cyclical + interaction features
    keep_cols = [
        "cell_id", "acq_date", "latitude", "longitude", "lat_index", "lon_index",
        "pair_id", TARGET_COL, WEIGHT_COL, "inclusion_probability", "eligible_background_count",
        "detection_count", "frp_mean", "frp_max", "source_labels", "lc_covered",
        "temp", "humidity", "wind", "vpd", "evi", "elevation_m",
        *LAND_COVER_CODES.values(),
    ]
    df_all = pd.concat([pos_cells[keep_cols], neg_cells[keep_cols]], ignore_index=True)
    df_all = add_shared_weather_and_time_features(df_all, date_col="acq_date")

    # Verify strict data invariants before writing
    assert not df_all.duplicated(["cell_id", "acq_date"]).any(), "Duplicate (cell_id, acq_date) detected!"
    assert np.isfinite(df_all[FEATURE_COLS].to_numpy(dtype=np.float32)).all(), "Non-finite features detected!"
    for col in FEATURE_COLS:
        df_all[col] = df_all[col].astype(np.float32)

    # Verify exact 1:1 balance per date
    daily_counts = df_all.groupby(["acq_date", TARGET_COL]).size().unstack(fill_value=0)
    assert (daily_counts[0] == daily_counts[1]).all(), "Date-level 1:1 class balance violated!"
    daily_counts.columns = ["controls", "positives"]
    daily_counts["total"] = daily_counts["controls"] + daily_counts["positives"]
    daily_counts.to_csv(results_v2_dir / "date_by_label_counts.csv")

    dataset_path = data_v2_dir / "dataset_v2.parquet"
    df_all.to_parquet(dataset_path, index=False)
    logger.info(f"Saved unified dataset: {dataset_path} ({len(df_all):,} rows)")

    # 8. Also generate Random-Uniform (RU) training controls (2018-02-01..2023-12-31) for R08
    logger.info("Building Random-Uniform (RU) training controls (2018-2023) for R08 comparison...")
    train_end = pd.Timestamp(cfg["splits"]["cal_end"])
    pos_train = pos_cells.loc[pos_cells["acq_date"] <= train_end]
    n_ru = len(pos_train)
    train_dates = np.sort(pos_train["acq_date"].unique())
    date_d_idx = np.array([day_to_idx[(pd.Timestamp(d) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")] for d in train_dates], dtype=np.int32)
    date_m_idx = np.array([month_to_idx[(pd.Timestamp(d).to_period("M") - 1).strftime("%Y-%m")] for d in train_dates], dtype=np.int32)
    date_to_tpos = {pd.Timestamp(d): i for i, d in enumerate(train_dates)}
    pos_key_set = set(
        zip(
            all_det_keys["cell_id"].map(dict(zip(land_cells["cell_id"], range(len(land_cells))))).fillna(-1).astype(int),
            pd.to_datetime(all_det_keys["acq_date"]).map(date_to_tpos).fillna(-1).astype(int),
        )
    )

    chosen_ci: list[np.ndarray] = []
    chosen_ti: list[np.ndarray] = []
    ru_seen: set[int] = set()
    n_cells_land = len(land_cells)
    n_tdates = len(train_dates)

    # Sample uniformly across (land_cell, train_date) integer pairs using vectorized lookups
    collected = 0
    while collected < n_ru:
        need = n_ru - collected
        batch_n = int(need * 1.15) + 10000
        ci_arr = rng.integers(0, n_cells_land, size=batch_n, dtype=np.int32)
        ti_arr = rng.integers(0, n_tdates, size=batch_n, dtype=np.int32)

        la_arr = all_cell_lat_idx[ci_arr]
        lo_arr = all_cell_lon_idx[ci_arr]
        d_i_arr = date_d_idx[ti_arr]
        m_i_arr = date_m_idx[ti_arr]

        valid_mask = (
            np.isfinite(evi_cube[m_i_arr, la_arr, lo_arr])
            & np.isfinite(era5_cube["temp"][d_i_arr, la_arr, lo_arr])
            & np.isfinite(era5_cube["humidity"][d_i_arr, la_arr, lo_arr])
            & np.isfinite(era5_cube["wind"][d_i_arr, la_arr, lo_arr])
            & np.isfinite(era5_cube["vpd"][d_i_arr, la_arr, lo_arr])
        )
        ci_arr = ci_arr[valid_mask]
        ti_arr = ti_arr[valid_mask]

        keep_c, keep_t = [], []
        for ci, ti in zip(ci_arr.tolist(), ti_arr.tolist()):
            flat_key = ci * n_tdates + ti
            if flat_key in ru_seen or (ci, ti) in pos_key_set:
                continue
            ru_seen.add(flat_key)
            keep_c.append(ci)
            keep_t.append(ti)
            collected += 1
            if collected >= n_ru:
                break
        if keep_c:
            chosen_ci.append(np.asarray(keep_c, dtype=np.int32))
            chosen_ti.append(np.asarray(keep_t, dtype=np.int32))

    ru_ci = np.concatenate(chosen_ci)
    ru_ti = np.concatenate(chosen_ti)
    ru_la = all_cell_lat_idx[ru_ci]
    ru_lo = all_cell_lon_idx[ru_ci]
    ru_di = date_d_idx[ru_ti]
    ru_mi = date_m_idx[ru_ti]

    df_ru_neg = land_cells.iloc[ru_ci][["cell_id", "latitude", "longitude", *static_cols]].reset_index(drop=True)
    df_ru_neg["acq_date"] = pd.to_datetime(train_dates[ru_ti])
    df_ru_neg[TARGET_COL] = np.int8(0)
    df_ru_neg["temp"] = era5_cube["temp"][ru_di, ru_la, ru_lo]
    df_ru_neg["humidity"] = era5_cube["humidity"][ru_di, ru_la, ru_lo]
    df_ru_neg["wind"] = era5_cube["wind"][ru_di, ru_la, ru_lo]
    df_ru_neg["vpd"] = era5_cube["vpd"][ru_di, ru_la, ru_lo]
    df_ru_neg["evi"] = evi_cube[ru_mi, ru_la, ru_lo]
    df_ru_neg = add_shared_weather_and_time_features(df_ru_neg, date_col="acq_date")
    for col in FEATURE_COLS:
        df_ru_neg[col] = df_ru_neg[col].astype(np.float32)
    ru_path = data_v2_dir / "ru_train_controls_v2.parquet"
    df_ru_neg.to_parquet(ru_path, index=False)
    logger.info(f"Saved Random-Uniform controls: {ru_path} ({len(df_ru_neg):,} rows)")

    # 9. Save complete data lineage report
    split_counts = {}
    for sname, a, b in [
        ("train", cfg["splits"]["train_start"], cfg["splits"]["train_end"]),
        ("val", cfg["splits"]["val_start"], cfg["splits"]["val_end"]),
        ("cal", cfg["splits"]["cal_start"], cfg["splits"]["cal_end"]),
        ("test", cfg["splits"]["test_start"], cfg["splits"]["test_end"]),
    ]:
        sub = df_all.loc[df_all["acq_date"].between(pd.Timestamp(a), pd.Timestamp(b))]
        split_counts[sname] = {
            "start": a,
            "end": b,
            "total_rows": int(len(sub)),
            "positives": int((sub[TARGET_COL] == 1).sum()),
            "controls": int((sub[TARGET_COL] == 0).sum()),
            "lc_covered_pct": round(float(sub["lc_covered"].mean() * 100.0), 2),
        }

    lineage = {
        "seed": seed,
        "grid_metadata": grid.metadata(),
        "vrt_metadata": vrt_meta,
        "firms_audit": firms_audit,
        "dropped_positives_missing_evi_or_era5": dropped_pos_evi_era5,
        "final_rows": int(len(df_all)),
        "final_positives": int((df_all[TARGET_COL] == 1).sum()),
        "final_controls": int((df_all[TARGET_COL] == 0).sum()),
        "lc_covered_rows": int(df_all["lc_covered"].sum()),
        "lc_covered_pct": round(float(df_all["lc_covered"].mean() * 100.0), 2),
        "split_counts": split_counts,
        "web_spatial_cache": str(web_cache_path),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (results_v2_dir / "data_lineage.json").write_text(json.dumps(lineage, indent=2), encoding="utf-8")
    logger.info(f"Dataset build complete in {lineage['elapsed_seconds']}s!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    main(args.config)
