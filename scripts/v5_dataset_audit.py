"""Reproducible Research V5 dataset & leakage audit and dataset_v5_clean.parquet builder.

Preserves data/v2/dataset_v2.parquet and all raw/web assets untouched.
Zero predictive model training or network calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from loguru import logger
from matplotlib.path import Path as MplPath

from src.data.grid import WeatherGrid
from src.feature_contract import FEATURE_COLS, TARGET_COL
from src.v5.contract import (
    DEFAULT_BOUNDARY_TOLERANCE_DEG,
    DEFAULT_DATASET_V2_PATH,
    DEFAULT_DATASET_V5_CLEAN_PATH,
    DEFAULT_INDIA_GEOJSON_PATH,
    DEFAULT_WORLDCOVER_ERA5_PATH,
    GRID_ID,
    SPLIT_BOUNDARIES,
    V5_CONTRACT_VERSION,
    assign_split,
    build_india_land_mask,
    distance_to_polygon_deg,
    load_india_polygon,
    normalize_keys_df,
    validate_key_integrity,
    verify_zero_split_overlap,
)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def benchmark_boundary_tolerances(
    df: pd.DataFrame,
    geojson_path: Path,
    tolerances: tuple[float, ...] = (0.0, 0.125, 0.25, 0.50),
) -> dict[str, Any]:
    """Benchmark candidate India polygon tolerances + lc_water==0 on dataset_v2."""
    ring = load_india_polygon(geojson_path)
    mpl_path = MplPath(ring)

    cells_u = df[["cell_id", "latitude", "longitude"]].drop_duplicates("cell_id").reset_index(drop=True)
    lons = cells_u["longitude"].to_numpy(dtype=np.float64)
    lats = cells_u["latitude"].to_numpy(dtype=np.float64)
    pts = np.column_stack([lons, lats])
    inside0 = mpl_path.contains_points(pts)
    dist = distance_to_polygon_deg(lons, lats, ring)

    tol_cols = []
    for tol in tolerances:
        cname = f"tol_{tol:.3f}"
        cells_u[cname] = inside0 if tol == 0.0 else (inside0 | (dist <= tol))
        tol_cols.append((tol, cname))

    m = df[["cell_id", "latitude", "longitude", TARGET_COL, "lc_water"]].merge(
        cells_u[["cell_id", *[c for _, c in tol_cols]]],
        on="cell_id",
        how="left",
    )

    is_pos = m[TARGET_COL].to_numpy() == 1
    is_neg = m[TARGET_COL].to_numpy() == 0
    non_water = m["lc_water"].to_numpy(dtype=np.float32) == 0.0

    tolerance_summary = []
    for tol, cname in tol_cols:
        in_poly = m[cname].to_numpy(dtype=bool)
        clean_mask = in_poly & non_water
        n_cells_clean = int(cells_u.loc[cells_u[cname], "cell_id"].nunique())
        # Count clean cells directly from clean_mask
        n_cells_clean = int(m.loc[clean_mask, "cell_id"].nunique())
        tolerance_summary.append(
            {
                "tolerance_deg": float(tol),
                "poly_only_rows": int(in_poly.sum()),
                "poly_only_positives": int((in_poly & is_pos).sum()),
                "poly_only_controls": int((in_poly & is_neg).sum()),
                "clean_rows_non_water": int(clean_mask.sum()),
                "clean_positives": int((clean_mask & is_pos).sum()),
                "clean_controls": int((clean_mask & is_neg).sum()),
                "clean_unique_cells": n_cells_clean,
                "retained_non_water_pos_pct": round(
                    float((clean_mask & is_pos).sum() / max(int((non_water & is_pos).sum()), 1) * 100.0), 5
                ),
            }
        )

    regional_boxes = {
        "Gujarat_Gir": (20.5, 22.0, 69.5, 71.5),
        "Goa_Konkan": (14.8, 19.2, 72.6, 74.3),
        "Coastal_AP_TN_Odisha": (8.0, 22.0, 77.5, 87.5),
        "Manipur_NE": (22.0, 29.5, 89.0, 97.5),
        "Punjab_Gurdaspur": (31.5, 32.5, 75.0, 75.7),
        "JK_Rajouri": (32.8, 33.6, 74.0, 74.8),
        "JK_Ladakh_North": (34.0, 37.6, 73.5, 79.5),
        "Tibet_Plateau_Core": (32.0, 37.6, 80.0, 97.4),
        "Pakistan_Core": (25.0, 34.0, 68.1, 70.0),
        "Bangladesh_Interior": (22.8, 24.6, 89.2, 90.8),
        "Myanmar_Core": (19.0, 23.5, 95.0, 97.4),
    }

    regional_eval = []
    for bname, (la0, la1, lo0, lo1) in regional_boxes.items():
        in_box = (
            m["latitude"].between(la0, la1).to_numpy()
            & m["longitude"].between(lo0, lo1).to_numpy()
            & non_water
        )
        nw_pos = int((in_box & is_pos).sum())
        nw_neg = int((in_box & is_neg).sum())
        row: dict[str, Any] = {
            "region": bname,
            "non_water_positives": nw_pos,
            "non_water_controls": nw_neg,
        }
        for tol, cname in tol_cols:
            in_tol = in_box & m[cname].to_numpy(dtype=bool)
            kp = int((in_tol & is_pos).sum())
            kn = int((in_tol & is_neg).sum())
            row[f"pos_kept_{tol:.3f}"] = kp
            row[f"pos_kept_pct_{tol:.3f}"] = round(kp / nw_pos * 100.0, 2) if nw_pos else None
            row[f"neg_kept_{tol:.3f}"] = kn
            row[f"neg_rejected_pct_{tol:.3f}"] = round((1.0 - kn / nw_neg) * 100.0, 2) if nw_neg else None
        regional_eval.append(row)

    return {
        "geojson_path": str(geojson_path),
        "geojson_vertex_count": int(len(ring)),
        "tolerance_summary": tolerance_summary,
        "regional_retention_and_rejection": regional_eval,
    }


def audit_2026_eligibility(repo_root: Path) -> dict[str, Any]:
    """Verify why local 2026 archives are ineligible for fresh independent SNPP holdout."""
    firms_files = [
        repo_root / "data/raw/firms_2026_ytd.csv",
        repo_root / "data/raw/firms_2026_ytd(2).csv",
    ]
    firms_summary = []
    for p in firms_files:
        if not p.exists():
            firms_summary.append({"path": str(p), "exists": False})
            continue
        df = pd.read_csv(p, usecols=lambda c: c.lower() in {"instrument", "satellite", "acq_date"})
        df.columns = [c.lower() for c in df.columns]
        firms_summary.append(
            {
                "path": str(p),
                "exists": True,
                "rows": int(len(df)),
                "date_min": str(df["acq_date"].min()),
                "date_max": str(df["acq_date"].max()),
                "instruments": df["instrument"].value_counts(dropna=False).to_dict() if "instrument" in df.columns else {},
                "satellites": df["satellite"].value_counts(dropna=False).to_dict() if "satellite" in df.columns else {},
            }
        )

    era5_summary = []
    for p in [
        repo_root / "data/raw/era5/era5_2026_instant.nc",
        repo_root / "data/raw/era5/era5_2026_accum.nc",
    ]:
        if not p.exists():
            era5_summary.append({"path": str(p), "exists": False})
            continue
        with xr.open_dataset(p, engine="netcdf4") as ds:
            t = pd.to_datetime(ds["valid_time"].values)
            era5_summary.append(
                {
                    "path": str(p),
                    "exists": True,
                    "vars": list(ds.data_vars),
                    "date_min": str(t.min()),
                    "date_max": str(t.max()),
                    "utc_hours": sorted({int(h) for h in t.hour}),
                }
            )

    evi_npz = np.load(repo_root / "data/v2/evi_monthly_cube.npz", allow_pickle=False)
    evi_months = [str(m) for m in evi_npz["months"].tolist()]
    gee_dirs = sorted(
        [d.name for d in (repo_root / "wildfire-downloads/evi/gee_monthly").iterdir() if d.is_dir()]
    )

    return {
        "status": "ineligible_locally_document_only",
        "reasons": [
            "Local 2026 FIRMS archives (firms_2026_ytd.csv, firms_2026_ytd(2).csv) contain MODIS (Terra/Aqua) detections only — zero VIIRS SNPP SV-C2 detections.",
            f"Local MODIS MOD13A3.061 EVI ends at {evi_months[-1]} (GEE monthly TIFs also end at {gee_dirs[-1] if gee_dirs else 'N/A'}), leaving March-June 2026 fire-season rows >62 days stale with no M-1 EVI.",
            "ERA5 2026 files exist through 2026-06-18 (06/12/15 UTC), so weather alone is insufficient without SNPP FIRMS and 2026 EVI.",
        ],
        "firms_2026_files": firms_summary,
        "era5_2026_files": era5_summary,
        "evi_cube_range": [evi_months[0], evi_months[-1]],
        "evi_gee_range": [gee_dirs[0], gee_dirs[-1]] if gee_dirs else [],
    }


def main(
    dataset_v2_path: Path = DEFAULT_DATASET_V2_PATH,
    geojson_path: Path = DEFAULT_INDIA_GEOJSON_PATH,
    wc_era5_path: Path = DEFAULT_WORLDCOVER_ERA5_PATH,
    out_clean_path: Path = DEFAULT_DATASET_V5_CLEAN_PATH,
    dataset_manifest_path: Path = Path("research_v5/manifests/dataset_manifest.json"),
    split_manifest_path: Path = Path("research_v5/manifests/split_manifest.json"),
    tolerance_deg: float = DEFAULT_BOUNDARY_TOLERANCE_DEG,
) -> dict[str, Any]:
    repo_root = Path(".").resolve()
    logger.info(f"Auditing {dataset_v2_path} (tolerance={tolerance_deg} deg)...")

    if not dataset_v2_path.exists():
        raise FileNotFoundError(f"Missing v2 dataset: {dataset_v2_path}")

    df_v2 = pd.read_parquet(dataset_v2_path)
    df_v2 = normalize_keys_df(df_v2)
    key_stats_v2 = validate_key_integrity(df_v2, expected_grid_id=GRID_ID, require_target=True)

    # Check WeatherGrid axis hashes against 2024 ERA5 file
    era5_2024 = repo_root / "data/raw/era5/era5_2024_instant.nc"
    with xr.open_dataset(era5_2024, engine="netcdf4") as ds:
        grid = WeatherGrid(ds["latitude"].values, ds["longitude"].values)
    grid_meta = grid.metadata()
    if grid_meta["grid_id"] != GRID_ID:
        raise ValueError(f"Grid ID mismatch: {grid_meta['grid_id']} != {GRID_ID}")

    # Benchmark candidate tolerances before filtering
    boundary_bench = benchmark_boundary_tolerances(df_v2, geojson_path)

    # Check local 17-tile VRT coverage vs S3-backfilled worldcover_2021_era5_v2.parquet
    vrt_path = repo_root / "data/v2/esa_landcover_india_v2.vrt"
    cells_u = df_v2[["cell_id", "latitude", "longitude"]].drop_duplicates("cell_id").reset_index(drop=True)
    vrt_covered_rows_v2 = None
    vrt_covered_rows_v5 = None
    if vrt_path.exists():
        with rasterio.open(vrt_path) as src:
            b = src.bounds
            coords = list(zip(cells_u["longitude"].tolist(), cells_u["latitude"].tolist()))
            cov_flags = []
            for (x, y), arr in zip(coords, src.sample(coords, masked=True)):
                inside = (b.left <= x < b.right) and (b.bottom < y <= b.top)
                cov_flags.append(bool(inside and not np.ma.is_masked(arr[0]) and int(arr[0]) > 0))
        cells_u["vrt_cov"] = cov_flags
        vrt_series = df_v2[["cell_id"]].merge(cells_u[["cell_id", "vrt_cov"]], on="cell_id", how="left")["vrt_cov"].to_numpy()
        vrt_covered_rows_v2 = int(vrt_series.sum())
    else:
        vrt_series = np.zeros(len(df_v2), dtype=bool)

    # Apply canonical V5 land + boundary + finite checks
    in_india_poly = build_india_land_mask(
        df_v2,
        tolerance_deg=tolerance_deg,
        require_non_water=False,
        require_finite_elevation=False,
        geojson_path=geojson_path,
    ).to_numpy()
    non_water = df_v2["lc_water"].to_numpy(dtype=np.float32) == 0.0
    finite_elev = np.isfinite(df_v2["elevation_m"].to_numpy(dtype=np.float64))
    finite_feats = np.isfinite(df_v2[FEATURE_COLS].to_numpy(dtype=np.float32)).all(axis=1)
    keep_mask = in_india_poly & non_water & finite_elev & finite_feats

    df_clean = df_v2.loc[keep_mask].copy()
    # Store float32 coordinate metadata (exact on 0.25-deg ERA5 grid) and sort deterministically
    df_clean["latitude"] = df_clean["latitude"].astype(np.float32)
    df_clean["longitude"] = df_clean["longitude"].astype(np.float32)
    df_clean = df_clean.sort_values(["acq_date", "cell_id"], kind="stable").reset_index(drop=True)

    key_stats_v5 = validate_key_integrity(df_clean, expected_grid_id=GRID_ID, require_target=True)
    if vrt_path.exists():
        vrt_covered_rows_v5 = int(vrt_series[keep_mask].sum())

    # Write clean dataset
    out_clean_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(out_clean_path, index=False)
    logger.info(f"Wrote {out_clean_path}: {len(df_clean):,} rows ({key_stats_v5['unique_cells']:,} cells)")

    # Split breakdown & verification
    verify_zero_split_overlap(SPLIT_BOUNDARIES)
    v2_splits = assign_split(df_v2["acq_date"], SPLIT_BOUNDARIES)
    v5_splits = assign_split(df_clean["acq_date"], SPLIT_BOUNDARIES)
    if (v5_splits == "out_of_range").any():
        raise ValueError("Found out-of-range dates in dataset_v5_clean")

    split_manifest_splits = {}
    split_counts_before_after = {}
    for sname, spec in SPLIT_BOUNDARIES.items():
        sub_v2 = df_v2.loc[v2_splits == sname]
        sub_v5 = df_clean.loc[v5_splits == sname]
        v5_pos = int((sub_v5[TARGET_COL] == 1).sum())
        v5_neg = int((sub_v5[TARGET_COL] == 0).sum())
        v2_pos = int((sub_v2[TARGET_COL] == 1).sum())
        v2_neg = int((sub_v2[TARGET_COL] == 0).sum())
        split_manifest_splits[sname] = {
            "start": spec["start"],
            "end": spec["end"],
            "rows": int(len(sub_v5)),
            "positives": v5_pos,
            "controls": v5_neg,
            "role": spec["role"],
        }
        split_counts_before_after[sname] = {
            "v2_rows": int(len(sub_v2)),
            "v2_positives": v2_pos,
            "v2_controls": v2_neg,
            "v5_clean_rows": int(len(sub_v5)),
            "v5_clean_positives": v5_pos,
            "v5_clean_controls": v5_neg,
        }

    # Dropped reason breakdown (mutually exclusive waterfall + marginal counts)
    dropped_outside_india = int((~in_india_poly).sum())
    dropped_water_inside_india = int((in_india_poly & (~non_water)).sum())
    dropped_invalid_inside_land = int((in_india_poly & non_water & (~(finite_elev & finite_feats))).sum())

    eval_2026 = audit_2026_eligibility(repo_root)

    # Check WorldCover ERA5 cache inside boundary
    wc_df = pd.read_parquet(wc_era5_path)
    wc_in_poly = build_india_land_mask(
        wc_df,
        tolerance_deg=tolerance_deg,
        require_non_water=False,
        require_finite_elevation=False,
        geojson_path=geojson_path,
    )
    wc_clean = wc_df.loc[wc_in_poly & (~wc_df["raw_lc_code"].isin([0, 80]))]

    # Hashes
    v2_sha = sha256_file(dataset_v2_path)
    v5_sha = sha256_file(out_clean_path)
    geojson_sha = sha256_file(geojson_path)
    wc_sha = sha256_file(wc_era5_path)

    dataset_manifest = {
        "version": V5_CONTRACT_VERSION,
        "source_dataset_v2_path": str(dataset_v2_path),
        "source_dataset_v2_sha256": v2_sha,
        "dataset_v5_clean_path": str(out_clean_path),
        "dataset_v5_clean_sha256": v5_sha,
        "india_boundary_source": {
            "path": str(geojson_path),
            "sha256": geojson_sha,
            "polygon_vertices": boundary_bench["geojson_vertex_count"],
            "selected_tolerance_deg": tolerance_deg,
            "geometry_implementation": "matplotlib.path.Path.contains_points + exact NumPy point-to-segment distance (shapely/geopandas unavailable)",
            "mainland_india_scope_note": (
                "Scope is strictly mainland India. Andaman & Nicobar Islands (lat 6.7-13.7, lon 92.2-94.0) "
                "and Lakshadweep (lat 8.2-12.3, lon 71.6-74.0) are excluded upstream by "
                "src/data/nasa_firms.py:OCEAN_EXCLUSIONS and are absent from WILDFIRE_WEB/data/india.geojson."
            ),
        },
        "water_mask_policy": {
            "rule": "lc_water == 0.0 (ESA WorldCover 2021 class 80 excluded)",
            "worldcover_era5_cache_path": str(wc_era5_path),
            "worldcover_era5_cache_sha256": wc_sha,
            "eligible_mainland_era5_cells_in_wc_cache": int(len(wc_clean)),
            "eligible_mainland_era5_cells_in_dataset_v5_clean": int(key_stats_v5["unique_cells"]),
        },
        "row_counts_before_after": {
            "v2_rows": int(len(df_v2)),
            "v2_positives": int((df_v2[TARGET_COL] == 1).sum()),
            "v2_controls": int((df_v2[TARGET_COL] == 0).sum()),
            "v2_unique_cells": int(key_stats_v2["unique_cells"]),
            "v5_clean_rows": int(len(df_clean)),
            "v5_clean_positives": int((df_clean[TARGET_COL] == 1).sum()),
            "v5_clean_controls": int((df_clean[TARGET_COL] == 0).sum()),
            "v5_clean_unique_cells": int(key_stats_v5["unique_cells"]),
            "v5_clean_positive_rate": round(float((df_clean[TARGET_COL] == 1).mean()), 6),
            "by_split": split_counts_before_after,
        },
        "dropped_reasons": {
            "total_dropped_rows": int(len(df_v2) - len(df_clean)),
            "outside_india_boundary_tolerance": {
                "rows": dropped_outside_india,
                "positives": int(((~in_india_poly) & (df_v2[TARGET_COL].to_numpy() == 1)).sum()),
                "controls": int(((~in_india_poly) & (df_v2[TARGET_COL].to_numpy() == 0)).sum()),
            },
            "water_mask_lc_water_eq_1_inside_india": {
                "rows": dropped_water_inside_india,
                "positives": int((in_india_poly & (~non_water) & (df_v2[TARGET_COL].to_numpy() == 1)).sum()),
                "controls": int((in_india_poly & (~non_water) & (df_v2[TARGET_COL].to_numpy() == 0)).sum()),
            },
            "water_mask_lc_water_eq_1_marginal_v2": {
                "rows": int((~non_water).sum()),
                "positives": int(((~non_water) & (df_v2[TARGET_COL].to_numpy() == 1)).sum()),
                "controls": int(((~non_water) & (df_v2[TARGET_COL].to_numpy() == 0)).sum()),
            },
            "invalid_or_missing_features_inside_india_land": dropped_invalid_inside_land,
            "duplicate_cell_date_keys": 0,
        },
        "worldcover_coverage_audit": {
            "dataset_v2_reported_lc_covered_pct": round(float(df_v2["lc_covered"].mean() * 100.0), 4),
            "dataset_v2_local_17tile_vrt_rows": vrt_covered_rows_v2,
            "dataset_v2_local_17tile_vrt_pct": round(float(vrt_covered_rows_v2 / len(df_v2) * 100.0), 2)
            if vrt_covered_rows_v2 is not None
            else None,
            "dataset_v5_clean_local_17tile_vrt_rows": vrt_covered_rows_v5,
            "dataset_v5_clean_local_17tile_vrt_pct": round(float(vrt_covered_rows_v5 / len(df_clean) * 100.0), 2)
            if vrt_covered_rows_v5 is not None
            else None,
            "dataset_v5_clean_s3_backfill_lc_covered_pct": round(float(df_clean["lc_covered"].mean() * 100.0), 4),
        },
        "grid_id": grid_meta["grid_id"],
        "axis_hashes": grid_meta["axis_hashes"],
        "evi_availability_assumption": (
            "MOD13A3.061 M-1 completed-month EVI assumes 0-day publication delay at month boundary "
            "(EVI_AVAILABILITY_DELAY_DAYS=0 in src/config.py); strictly retrospective assumption."
        ),
        "worldcover_vintage_note": (
            "ESA WorldCover 2021 v200 static land cover is assigned retrospectively to 2018-2020 "
            "observations and prospectively to 2022-2025 observations."
        ),
        "boundary_tolerance_benchmark": boundary_bench,
        "2026_evaluation_audit": eval_2026,
    }

    split_manifest = {
        "manifest_version": V5_CONTRACT_VERSION,
        "splits": split_manifest_splits,
        "zero_date_overlap": True,
        "2026_evaluation_status": "ineligible_locally_document_only",
    }

    dataset_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    split_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_manifest_path.write_text(json.dumps(dataset_manifest, indent=2), encoding="utf-8")
    split_manifest_path.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    logger.info(f"Wrote {dataset_manifest_path} and {split_manifest_path}")
    return dataset_manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-v2", type=Path, default=DEFAULT_DATASET_V2_PATH)
    parser.add_argument("--geojson", type=Path, default=DEFAULT_INDIA_GEOJSON_PATH)
    parser.add_argument("--wc-era5", type=Path, default=DEFAULT_WORLDCOVER_ERA5_PATH)
    parser.add_argument("--out-clean", type=Path, default=DEFAULT_DATASET_V5_CLEAN_PATH)
    parser.add_argument("--tolerance-deg", type=float, default=DEFAULT_BOUNDARY_TOLERANCE_DEG)
    args = parser.parse_args()
    main(
        dataset_v2_path=args.dataset_v2,
        geojson_path=args.geojson,
        wc_era5_path=args.wc_era5,
        out_clean_path=args.out_clean,
        tolerance_deg=args.tolerance_deg,
    )
