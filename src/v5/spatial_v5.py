"""Research V5 spatial generalization, India-clipped ecological zones, and regional sample weighting.

Implements:
- Clipped mainland-India non-water ecological zone assignment (`cell_zone_map_v5.parquet`)
- Strictly Train-split-derived bounded regional sample weights (`regional_weight_table_v5.parquet`)
- Deterministic `load_cell_zone_map()` and `compute_regional_weights(df_keys, zone_map, weight_table)`
- Regional covariate shift (SMD, Wasserstein) and per-zone classification error analysis helpers for M6.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.v5.contract import SPLIT_BOUNDARIES, assign_split

DEFAULT_CELL_ZONE_MAP_PATH = Path("data/v5/cell_zone_map_v5.parquet")
DEFAULT_REGIONAL_WEIGHT_TABLE_PATH = Path("data/v5/regional_weight_table_v5.parquet")
DEFAULT_REGIONAL_EVAL_PATH = Path("data/v5/regional_eval_v5.parquet")

OTHER_ZONE_NAME = "Other_Mainland_India"
DEFAULT_HIMALAYA_ELEVATION_CUTOFF_M = 500.0
DEFAULT_WEIGHT_MIN = 0.5
DEFAULT_WEIGHT_MAX = 3.0

# Canonical rectangular bounds from configs/pipeline_v2.yaml (lozo.zones),
# clipped in V5 to the verified 4,694-cell mainland-India non-water domain.
ZONE_BOXES: dict[str, dict[str, float | int]] = {
    "Central_Dry_Deciduous": {
        "lat_min": 18.0,
        "lat_max": 26.0,
        "lon_min": 74.0,
        "lon_max": 86.0,
        "utm_epsg": 32644,
    },
    "North_East_Moist": {
        "lat_min": 22.0,
        "lat_max": 28.0,
        "lon_min": 89.0,
        "lon_max": 97.0,
        "utm_epsg": 32646,
    },
    "Western_Himalaya": {
        "lat_min": 28.0,
        "lat_max": 33.5,
        "lon_min": 75.0,
        "lon_max": 82.0,
        "utm_epsg": 32644,
    },
    "Peninsular_Coast_Ghats": {
        "lat_min": 8.0,
        "lat_max": 16.0,
        "lon_min": 74.0,
        "lon_max": 80.5,
        "utm_epsg": 32643,
    },
    "Indo_Gangetic_Plains": {
        "lat_min": 26.0,
        "lat_max": 32.0,
        "lon_min": 73.0,
        "lon_max": 89.0,
        "utm_epsg": 32644,
    },
    "Rajasthan_Arid": {
        "lat_min": 24.0,
        "lat_max": 30.0,
        "lon_min": 69.0,
        "lon_max": 75.0,
        "utm_epsg": 32643,
    },
}

ZONE_ORDER: list[str] = [
    "North_East_Moist",
    "Rajasthan_Arid",
    "Western_Himalaya",
    "Peninsular_Coast_Ghats",
    "Indo_Gangetic_Plains",
    "Central_Dry_Deciduous",
    OTHER_ZONE_NAME,
]


def assign_disjoint_zones(
    cells_df: pd.DataFrame,
    zones: dict[str, dict[str, float | int]] = ZONE_BOXES,
    himalaya_elev_cutoff_m: float = DEFAULT_HIMALAYA_ELEVATION_CUTOFF_M,
) -> pd.DataFrame:
    """Assign each unique mainland-India cell to a single disjoint ecological zone.

    Overlapping bounding-box rules (deterministic):
    1. `North_East_Moist` takes precedence on its 89.0E boundary overlap with `Indo_Gangetic_Plains`.
    2. `Rajasthan_Arid` takes precedence over `Indo_Gangetic_Plains` and `Central_Dry_Deciduous`.
    3. `Western_Himalaya` vs `Indo_Gangetic_Plains` overlap (`28-32N, 75-82E`): cells with
       `elevation_m >= 500.0` go to `Western_Himalaya`; lower-elevation Punjab/Haryana/Terai plains
       go to `Indo_Gangetic_Plains` (falling back to `latitude >= 30.0` if `elevation_m` is absent).
    4. `Indo_Gangetic_Plains` (`lat >= 26.0`) takes the shared `lat == 26.0` line over `Central_Dry_Deciduous`.
    5. `Peninsular_Coast_Ghats` takes precedence if ever overlapping `Central_Dry_Deciduous`.
    6. Remaining mainland-India non-water cells outside all 6 boxes are labeled `Other_Mainland_India`.
    """
    required = {"cell_id", "latitude", "longitude"}
    missing = required - set(cells_df.columns)
    if missing:
        raise ValueError(f"cells_df missing required columns: {sorted(missing)}")

    unique_cols = ["cell_id", "latitude", "longitude"] + (["elevation_m"] if "elevation_m" in cells_df.columns else [])
    work = cells_df[unique_cols].drop_duplicates(subset=["cell_id"]).sort_values("cell_id").reset_index(drop=True)

    lat = work["latitude"].to_numpy(dtype=np.float64)
    lon = work["longitude"].to_numpy(dtype=np.float64)
    has_elev = "elevation_m" in work.columns
    elev = work["elevation_m"].to_numpy(dtype=np.float64) if has_elev else None

    hits: dict[str, np.ndarray] = {}
    for zname, b in zones.items():
        hits[zname] = (
            (lat >= float(b["lat_min"]))
            & (lat <= float(b["lat_max"]))
            & (lon >= float(b["lon_min"]))
            & (lon <= float(b["lon_max"]))
        )

    hit_matrix = np.column_stack([hits[z] for z in zones])
    hit_count = hit_matrix.sum(axis=1)
    overlapping_flag = hit_count > 1

    # Assign in reverse priority so higher-priority rules overwrite lower-priority ones
    assigned = np.full(len(work), OTHER_ZONE_NAME, dtype=object)
    if "Central_Dry_Deciduous" in hits:
        assigned[hits["Central_Dry_Deciduous"]] = "Central_Dry_Deciduous"
    if "Peninsular_Coast_Ghats" in hits:
        assigned[hits["Peninsular_Coast_Ghats"]] = "Peninsular_Coast_Ghats"
    if "Indo_Gangetic_Plains" in hits:
        assigned[hits["Indo_Gangetic_Plains"]] = "Indo_Gangetic_Plains"
    if "Western_Himalaya" in hits:
        wh_mask = hits["Western_Himalaya"]
        if "Indo_Gangetic_Plains" in hits:
            both = wh_mask & hits["Indo_Gangetic_Plains"]
            only_wh = wh_mask & (~hits["Indo_Gangetic_Plains"])
            assigned[only_wh] = "Western_Himalaya"
            if has_elev and elev is not None:
                mountain = both & (elev >= float(himalaya_elev_cutoff_m))
            else:
                mountain = both & (lat >= 30.0)
            assigned[mountain] = "Western_Himalaya"
            # Non-mountain overlap remains Indo_Gangetic_Plains
        else:
            assigned[wh_mask] = "Western_Himalaya"
    if "Rajasthan_Arid" in hits:
        assigned[hits["Rajasthan_Arid"]] = "Rajasthan_Arid"
    if "North_East_Moist" in hits:
        assigned[hits["North_East_Moist"]] = "North_East_Moist"

    out = pd.DataFrame(
        {
            "cell_id": work["cell_id"].astype(str),
            "latitude": work["latitude"].astype(np.float32),
            "longitude": work["longitude"].astype(np.float32),
            "zone": pd.Series(assigned, dtype="object").astype(str),
            "overlapping_boxes_flag": overlapping_flag.astype(bool),
        }
    )
    return out


def load_cell_zone_map(path: Path | str = DEFAULT_CELL_ZONE_MAP_PATH) -> pd.DataFrame:
    """Load and validate the canonical India-clipped `cell_id -> zone` lookup table."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Cell zone map not found: {p}")
    df = pd.read_parquet(p)
    req = {"cell_id", "latitude", "longitude", "zone", "overlapping_boxes_flag"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"cell_zone_map missing columns: {sorted(missing)}")
    if df["cell_id"].duplicated().any():
        raise ValueError("cell_zone_map contains duplicate cell_id entries")
    if df[["cell_id", "zone"]].isna().any().any():
        raise ValueError("cell_zone_map contains null cell_id or zone entries")
    df["cell_id"] = df["cell_id"].astype(str)
    df["zone"] = df["zone"].astype(str)
    return df


def build_regional_weight_table(
    train_df: pd.DataFrame,
    zone_map: pd.DataFrame,
    min_weight: float = DEFAULT_WEIGHT_MIN,
    max_weight: float = DEFAULT_WEIGHT_MAX,
) -> pd.DataFrame:
    """Compute bounded inverse-sqrt regional sample weights strictly from the `train` split.

    Formula per zone z:
        w_raw(z) = sqrt(N_train / (K * N_z))
        w_norm(z) = w_raw(z) / mean_train(w_raw)
        w_regional(z) = clip(w_norm(z), min_weight, max_weight)
    """
    if min_weight <= 0 or min_weight > max_weight:
        raise ValueError(f"Invalid weight bounds [{min_weight}, {max_weight}]")
    if "acq_date" in train_df.columns:
        splits = assign_split(train_df["acq_date"])
        non_train = splits != "train"
        if non_train.any():
            raise ValueError(
                f"build_regional_weight_table received {int(non_train.sum())} non-train rows; "
                "regional weights must be derived strictly from train (2018-02-01..2022-12-31)."
            )
    if "cell_id" not in train_df.columns or "fire_detected" not in train_df.columns:
        raise ValueError("train_df must contain `cell_id` and `fire_detected`")

    merged = train_df[["cell_id", "fire_detected"]].copy()
    merged["cell_id"] = merged["cell_id"].astype(str)
    z_lookup = zone_map[["cell_id", "zone"]].drop_duplicates("cell_id")
    merged = merged.merge(z_lookup, on="cell_id", how="left")
    if merged["zone"].isna().any():
        n_miss = int(merged["zone"].isna().sum())
        raise ValueError(f"{n_miss} train rows could not be mapped to an ecological zone")

    stats = (
        merged.groupby("zone", as_index=False)
        .agg(
            n_cells=("cell_id", "nunique"),
            train_rows=("fire_detected", "size"),
            train_positives=("fire_detected", "sum"),
        )
    )
    stats["train_positives"] = stats["train_positives"].astype(np.int64)
    stats["train_rows"] = stats["train_rows"].astype(np.int64)
    stats["train_controls"] = (stats["train_rows"] - stats["train_positives"]).astype(np.int64)
    stats["train_pos_rate"] = (stats["train_positives"] / stats["train_rows"]).astype(np.float64)

    n_total = float(stats["train_rows"].sum())
    n_zones = float(len(stats))
    raw_w = np.sqrt(n_total / (n_zones * stats["train_rows"].to_numpy(dtype=np.float64)))
    row_weighted_mean = float(np.average(raw_w, weights=stats["train_rows"].to_numpy(dtype=np.float64)))
    norm_w = raw_w / row_weighted_mean
    capped_w = np.clip(norm_w, float(min_weight), float(max_weight))

    stats["train_share"] = (stats["train_rows"] / n_total).astype(np.float64)
    stats["raw_inv_sqrt_weight"] = raw_w.astype(np.float64)
    stats["normalized_weight"] = norm_w.astype(np.float64)
    stats["w_regional"] = capped_w.astype(np.float32)
    stats["weight_min_cap"] = np.float32(min_weight)
    stats["weight_max_cap"] = np.float32(max_weight)
    stats["weighting_formula"] = "inverse_sqrt_zone_frequency_train_normalized_capped"

    order_rank = {z: i for i, z in enumerate(ZONE_ORDER)}
    stats["_rank"] = stats["zone"].map(lambda z: order_rank.get(z, 999))
    stats = stats.sort_values(["_rank", "zone"]).drop(columns=["_rank"]).reset_index(drop=True)
    return stats


def load_regional_weight_table(path: Path | str = DEFAULT_REGIONAL_WEIGHT_TABLE_PATH) -> pd.DataFrame:
    """Load and validate `regional_weight_table_v5.parquet`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Regional weight table not found: {p}")
    df = pd.read_parquet(p)
    req = {"zone", "w_regional"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"regional_weight_table missing columns: {sorted(missing)}")
    if df["w_regional"].isna().any() or (df["w_regional"] <= 0).any():
        raise ValueError("regional_weight_table contains invalid non-positive or NaN w_regional")
    return df


def compute_regional_weights(
    df_keys: pd.DataFrame,
    zone_map: pd.DataFrame | Path | str | None = None,
    weight_table: pd.DataFrame | Path | str | None = None,
    default_weight: float = 1.0,
) -> np.ndarray:
    """Deterministically score any `(cell_id, acq_date)` DataFrame with bounded regional weights.

    Parameters
    ----------
    df_keys:
        DataFrame containing `cell_id` (or pre-joined `zone`). Row order is strictly preserved.
    zone_map:
        DataFrame or path to `cell_zone_map_v5.parquet`. Defaults to `DEFAULT_CELL_ZONE_MAP_PATH`.
    weight_table:
        DataFrame or path to `regional_weight_table_v5.parquet`. Defaults to `DEFAULT_REGIONAL_WEIGHT_TABLE_PATH`.
    default_weight:
        Fallback weight if an unseen `cell_id` or `zone` is passed (default `1.0`).
    """
    if len(df_keys) == 0:
        return np.empty(0, dtype=np.float32)

    if isinstance(weight_table, (str, Path)) or weight_table is None:
        wt_df = load_regional_weight_table(
            DEFAULT_REGIONAL_WEIGHT_TABLE_PATH if weight_table is None else weight_table
        )
    else:
        wt_df = weight_table

    if "zone" in df_keys.columns:
        zones_series = df_keys["zone"].astype(str)
    else:
        if "cell_id" not in df_keys.columns:
            raise ValueError("df_keys must contain `cell_id` (or `zone`)")
        if isinstance(zone_map, (str, Path)) or zone_map is None:
            zm_df = load_cell_zone_map(
                DEFAULT_CELL_ZONE_MAP_PATH if zone_map is None else zone_map
            )
        else:
            zm_df = zone_map
        cell_to_zone = dict(zip(zm_df["cell_id"].astype(str), zm_df["zone"].astype(str)))
        zones_series = df_keys["cell_id"].astype(str).map(cell_to_zone)

    if "fire_detected" in wt_df.columns and "fire_detected" in df_keys.columns:
        pair_map = dict(
            zip(
                zip(wt_df["zone"].astype(str), wt_df["fire_detected"].astype(int)),
                wt_df["w_regional"].astype(np.float32),
            )
        )
        pairs = zip(zones_series.fillna("__UNKNOWN__"), df_keys["fire_detected"].astype(int))
        weights = np.array([pair_map.get(k, default_weight) for k in pairs], dtype=np.float32)
    else:
        zone_to_w = dict(zip(wt_df["zone"].astype(str), wt_df["w_regional"].astype(np.float32)))
        weights = zones_series.map(zone_to_w).fillna(float(default_weight)).to_numpy(dtype=np.float32)

    return weights


def compute_zone_covariate_shifts(
    df: pd.DataFrame,
    zone_col: str = "zone",
    feature_cols: list[str] | None = None,
    max_wasserstein_samples: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute Zone-vs-Rest Standardized Mean Difference (SMD) and 1D Wasserstein distance."""
    if zone_col not in df.columns:
        raise ValueError(f"Missing zone_col={zone_col}")
    if feature_cols is None:
        feature_cols = [
            "temp",
            "humidity",
            "wind",
            "vpd",
            "evi",
            "elevation_m",
            "lc_tree_cover",
            "lc_cropland",
            "lc_shrubland",
            "lc_grassland",
        ]
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    zones_present = [z for z in ZONE_ORDER if z in set(df[zone_col])] + sorted(
        set(df[zone_col]) - set(ZONE_ORDER)
    )
    for z in zones_present:
        in_m = (df[zone_col] == z).to_numpy()
        out_m = ~in_m
        if not in_m.any() or not out_m.any():
            continue
        for feat in feature_cols:
            if feat not in df.columns:
                continue
            a = df.loc[in_m, feat].to_numpy(dtype=np.float64)
            b = df.loc[out_m, feat].to_numpy(dtype=np.float64)
            a = a[np.isfinite(a)]
            b = b[np.isfinite(b)]
            if len(a) == 0 or len(b) == 0:
                continue
            mu_a, mu_b = float(a.mean()), float(b.mean())
            sd_a, sd_b = float(a.std(ddof=0)), float(b.std(ddof=0))
            pooled = float(np.sqrt(0.5 * (sd_a * sd_a + sd_b * sd_b)))
            smd = (mu_a - mu_b) / pooled if pooled > 1e-12 else 0.0
            a_sub = a if len(a) <= max_wasserstein_samples else rng.choice(a, size=max_wasserstein_samples, replace=False)
            b_sub = b if len(b) <= max_wasserstein_samples else rng.choice(b, size=max_wasserstein_samples, replace=False)
            w_dist = float(wasserstein_distance(a_sub, b_sub))
            rows.append(
                {
                    "zone": z,
                    "feature": feat,
                    "zone_mean": mu_a,
                    "zone_std": sd_a,
                    "rest_mean": mu_b,
                    "rest_std": sd_b,
                    "smd": smd,
                    "abs_smd": abs(smd),
                    "wasserstein_1d": w_dist,
                }
            )
    return pd.DataFrame(rows)


def compute_regional_classification_metrics(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray | pd.Series,
    zones: np.ndarray | pd.Series,
    threshold: float,
    sample_weights: np.ndarray | None = None,
    dataset_regime: str | None = None,
) -> pd.DataFrame:
    """Compute per-zone confusion matrices, FPR, precision, recall, F1, ROC-AUC, PR-AUC, and Brier.

    Matches `research_v5/results/regional_metrics.schema.json` columns for M6 integration.
    """
    y = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    z_arr = np.asarray(zones, dtype=object)
    if not (len(y) == len(p) == len(z_arr)):
        raise ValueError("y_true, probs, and zones must have identical lengths")
    w_arr = None if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)

    preds = (p >= float(threshold)).astype(np.int32)
    present = [z for z in ZONE_ORDER if z in set(z_arr)] + sorted(set(z_arr) - set(ZONE_ORDER))

    rows: list[dict[str, Any]] = []
    for z in present:
        mask = z_arr == z
        yz = y[mask]
        pz = p[mask]
        predz = preds[mask]
        wz = None if w_arr is None else w_arr[mask]

        tn, fp, fn, tp = confusion_matrix(yz, predz, labels=[0, 1]).ravel()
        n_pos = int((yz == 1).sum())
        n_neg = int((yz == 0).sum())
        n_rows = int(len(yz))
        prevalence = float(np.average(yz, weights=wz)) if wz is not None and wz.sum() > 0 else (n_pos / n_rows if n_rows else 0.0)
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

        both_classes = len(np.unique(yz)) >= 2
        roc_auc = float(roc_auc_score(yz, pz, sample_weight=wz)) if both_classes else float("nan")
        pr_auc = float(average_precision_score(yz, pz, sample_weight=wz)) if both_classes else float("nan")
        brier = float(brier_score_loss(yz, pz, sample_weight=wz)) if n_rows > 0 else float("nan")
        prec = float(precision_score(yz, predz, sample_weight=wz, zero_division=0))
        rec = float(recall_score(yz, predz, sample_weight=wz, zero_division=0))
        f1 = float(f1_score(yz, predz, sample_weight=wz, zero_division=0))

        row: dict[str, Any] = {
            "zone": str(z),
            "n_rows": n_rows,
            "positives": n_pos,
            "controls": n_neg,
            "prevalence": prevalence,
            "roc_auc": roc_auc,
            "pr_auc_ap": pr_auc,
            "brier": brier,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "fpr": fpr,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }
        if dataset_regime is not None:
            row["dataset_regime"] = str(dataset_regime)
        rows.append(row)

    df_out = pd.DataFrame(rows)
    if dataset_regime is not None and not df_out.empty:
        cols = ["zone", "dataset_regime"] + [c for c in df_out.columns if c not in ("zone", "dataset_regime")]
        df_out = df_out[cols]
    return df_out
