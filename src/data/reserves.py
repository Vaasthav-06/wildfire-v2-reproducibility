"""Shared reader for portal reserve datasets stored inside WILDFIRE_WEB.

Instead of copying Kukrail and other reserve files into data/v2, this module
reads the existing GeoJSON boundaries, Sentinel-2 index GeoTIFFs, and
WorldCover sample packs directly from WILDFIRE_WEB so there is one source of truth.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as rio_transform

from src.data.grid import WeatherGrid


# Mapping from WorldCover remap labels stored in *_wc_samples.npz
WC_SAMPLE_CLASS_NAMES = {
    0: "Forest",
    1: "Agriculture",
    2: "Settlement/construction",
    3: "Bare soil",
    4: "Water",
    5: "Other vegetation",
}


def _ring_area_utm_m2(ring: list[list[float]], dst_crs: str) -> float:
    """Project one GeoJSON ring to UTM meters and compute its shoelace area."""
    xs = [pt[0] for pt in ring]
    ys = [pt[1] for pt in ring]
    px, py = rio_transform("EPSG:4326", dst_crs, xs, ys)
    x = np.asarray(px, dtype=np.float64)
    y = np.asarray(py, dtype=np.float64)
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _geom_area_utm_m2(geom: dict[str, Any], dst_crs: str) -> float:
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon" and coords:
        outer = _ring_area_utm_m2(coords[0], dst_crs)
        holes = sum(_ring_area_utm_m2(hole, dst_crs) for hole in coords[1:])
        return max(outer - holes, 0.0)
    if gtype == "MultiPolygon":
        total = 0.0
        for poly in coords:
            if poly:
                outer = _ring_area_utm_m2(poly[0], dst_crs)
                holes = sum(_ring_area_utm_m2(hole, dst_crs) for hole in poly[1:])
                total += max(outer - holes, 0.0)
        return total
    return 0.0


def _geom_bounds(geom: dict[str, Any]) -> tuple[float, float, float, float]:
    pts: list[list[float]] = []
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        for ring in coords:
            pts.extend(ring)
    elif gtype == "MultiPolygon":
        for poly in coords:
            for ring in poly:
                pts.extend(ring)
    arr = np.asarray(pts, dtype=np.float64)
    return (
        float(arr[:, 0].min()),
        float(arr[:, 1].min()),
        float(arr[:, 0].max()),
        float(arr[:, 1].max()),
    )


def load_reserve_boundaries(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Load boundary GeoJSONs for all configured portal reserves and compute projected areas."""
    boundaries_dir: Path = cfg["paths"]["web_boundaries_dir"]
    reserves_cfg: dict[str, dict[str, Any]] = cfg["reserves"]
    records: dict[str, dict[str, Any]] = {}

    for rid, meta in reserves_cfg.items():
        gj_path = boundaries_dir / f"{rid}_boundary.geojson"
        if not gj_path.exists():
            continue
        with gj_path.open("r", encoding="utf-8") as fh:
            gj = json.load(fh)

        geoms = [feat["geometry"] for feat in gj.get("features", []) if feat.get("geometry")]
        if not geoms:
            continue

        # Compute exact area in local UTM meters (fixes N04)
        utm_epsg = int(meta["utm_epsg"])
        dst_crs = f"EPSG:{utm_epsg}"
        utm_m2 = sum(_geom_area_utm_m2(g, dst_crs) for g in geoms)

        all_bounds = [_geom_bounds(g) for g in geoms]
        lon_min = min(b[0] for b in all_bounds)
        lat_min = min(b[1] for b in all_bounds)
        lon_max = max(b[2] for b in all_bounds)
        lat_max = max(b[3] for b in all_bounds)

        records[rid] = {
            "id": rid,
            "name": meta["name"],
            "state": meta["state"],
            "utm_epsg": utm_epsg,
            "boundary_path": str(gj_path),
            "area_ha_utm": round(utm_m2 / 10_000.0, 2),
            "bounds_lonlat": [round(lon_min, 5), round(lat_min, 5), round(lon_max, 5), round(lat_max, 5)],
            "reported_window_note": meta["reported_window_note"],
        }
    return records


def inventory_reserve_imagery(cfg: dict[str, Any]) -> dict[str, Any]:
    """Summarize all GeoTIFF composites and WorldCover NPZ samples in WILDFIRE_WEB."""
    imagery_dir: Path = cfg["paths"]["web_imagery_dir"]
    boundaries = load_reserve_boundaries(cfg)
    band_names = ["NDVI", "EVI", "NBR", "NDMI", "BSI"]

    summary: dict[str, Any] = {}
    for rid, binfo in boundaries.items():
        rdir = imagery_dir / rid
        tifs = sorted(rdir.rglob("*.tif")) if rdir.exists() else []
        rasters = []
        for tif in tifs:
            year_str = tif.parent.name if tif.parent.name.isdigit() else "unknown"
            with rasterio.open(tif) as src:
                data = src.read()
                finite_mask = np.isfinite(data).all(axis=0)
                valid_pct = round(float(finite_mask.mean() * 100.0), 2)
                mid_lat = (src.bounds.bottom + src.bounds.top) / 2.0
                px_w_m = abs(src.transform.a) * 111_320.0 * np.cos(np.deg2rad(mid_lat))
                px_h_m = abs(src.transform.e) * 110_574.0
                band_stats = {}
                for bi, bname in enumerate(band_names[: src.count]):
                    vals = data[bi]
                    vals = vals[np.isfinite(vals)]
                    band_stats[bname] = {
                        "mean": round(float(vals.mean()), 4) if len(vals) else None,
                        "std": round(float(vals.std()), 4) if len(vals) else None,
                    }
                rasters.append(
                    {
                        "year": int(year_str) if year_str.isdigit() else year_str,
                        "file": str(tif),
                        "size_mb": round(tif.stat().st_size / (1024 * 1024), 2),
                        "width": int(src.width),
                        "height": int(src.height),
                        "bands": int(src.count),
                        "crs": str(src.crs),
                        "approx_pixel_m": [round(float(px_w_m), 1), round(float(px_h_m), 1)],
                        "valid_pixel_pct": valid_pct,
                        "band_stats": band_stats,
                    }
                )

        npz_path = imagery_dir / f"{rid}_wc_samples.npz"
        wc_summary = None
        if npz_path.exists():
            npz = np.load(npz_path)
            u, c = np.unique(npz["y"], return_counts=True)
            wc_summary = {
                "file": str(npz_path),
                "total_samples": int(len(npz["y"])),
                "n_features": int(npz["X"].shape[1]),
                "class_counts": {
                    WC_SAMPLE_CLASS_NAMES.get(int(k), str(k)): int(v)
                    for k, v in zip(u, c)
                },
            }

        summary[rid] = {
            "id": rid,
            "name": binfo["name"],
            "state": binfo["state"],
            "utm_epsg": binfo["utm_epsg"],
            "area_ha_utm": binfo["area_ha_utm"],
            "bounds_lonlat": binfo["bounds_lonlat"],
            "reported_window_note": binfo["reported_window_note"],
            "rasters": rasters,
            "worldcover_samples": wc_summary,
        }
    return summary


def map_reserves_to_era5_cells(
    cfg: dict[str, Any], grid: WeatherGrid
) -> pd.DataFrame:
    """Find canonical ERA5 grid cells overlapping each portal reserve bounding box.

    Why: enables Stage 1 predictions and error audits specifically over Kukrail,
    Corbett, Jyotikuchi, Laisong, and Similipal using one shared grid key.
    """
    boundaries = load_reserve_boundaries(cfg)
    cells = grid.cells()
    lat_step = float(np.median(np.diff(grid.lat))) / 2.0
    lon_step = float(np.median(np.diff(grid.lon))) / 2.0

    rows = []
    for rid, meta in boundaries.items():
        lon_min, lat_min, lon_max, lat_max = meta["bounds_lonlat"]
        mask = (
            cells["latitude"].between(lat_min - lat_step, lat_max + lat_step)
            & cells["longitude"].between(lon_min - lon_step, lon_max + lon_step)
        )
        matched = cells.loc[mask, ["cell_id", "latitude", "longitude"]].copy()
        matched["reserve_id"] = rid
        matched["reserve_name"] = meta["name"]
        rows.append(matched)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
