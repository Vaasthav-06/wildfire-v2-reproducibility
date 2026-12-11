"""Isolated, resumable Research V5 LOZO and coordinate/fire-history ablation runner.

Executes:
1. Six-fold Leave-One-Zone-Out (LOZO) spatial generalization for A0 (principal 36 features)
   with 0.5-degree zone-box spatial buffer, 500,000-row deterministic stratified train cap,
   decoupled cal calibration, calibrated-val thresholds, and 2024-2025 test evaluation
   under both `balanced_1to1` and `prevalence_background` regimes.
2. Controlled coordinate & fire-history ablation (A0, A1, A2, A3) under both:
   - Chronological 2024-2025 evaluation (reusing frozen `v5_model.pkl` for A0 after exact
     hash/feature/cohort verification; fitting A1-A3 with identical rows, weights, seed).
   - Six-fold LOZO evaluation (reusing LOZO A0 fold fits; fitting A1-A3 x 6 zones).
3. Paired year-month x zone block-bootstrap contrasts (A1-A0, A3-A0) for chronological
   and LOZO evaluations.

All outputs are isolated under `research_v5/experiments/` and never overwrite frozen
`research_v5/artifacts/v5_model.pkl` or `research_v5/results/*.csv`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from loguru import logger

from src.v5.contract import KEY_COLS, TARGET_COL, assign_split, verify_zero_split_overlap
from src.v5.eval_v5 import (
    apply_calibrator,
    block_bootstrap_auc_ci,
    build_year_month_zone_blocks,
    compute_classification_metrics,
    fit_and_select_calibrator,
    load_evaluation_config,
    select_thresholds_on_val,
)
from src.v5.features_v5 import (
    DEFAULT_CELL_STATIC_PATH,
    DEFAULT_FEATURE_CUBE_PATH,
    get_feature_names,
    materialize_features,
)
from src.v5.model_v5 import (
    DEFAULT_SPLIT_MANIFEST_PATH,
    compute_sha256,
    compute_total_weights,
    detect_gpu_support,
    load_model_artifact,
    load_model_config,
    predict_raw_scores,
    train_v5_model,
)
from src.v5.sampling_v5 import DEFAULT_SAMPLE_WEIGHTS_PATH, DEFAULT_SAMPLING_TRAIN_PATH
from src.v5.spatial_v5 import (
    DEFAULT_CELL_ZONE_MAP_PATH,
    DEFAULT_REGIONAL_WEIGHT_TABLE_PATH,
    build_regional_weight_table,
    load_cell_zone_map,
)

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "research_v5" / "experiments"
ARTIFACTS_DIR = EXP_DIR / "artifacts"
CHECKPOINTS_DIR = EXP_DIR / "checkpoints"
MANIFESTS_DIR = EXP_DIR / "manifests"
PREDICTIONS_DIR = EXP_DIR / "predictions"
RESULTS_DIR = EXP_DIR / "results"
LOGS_DIR = EXP_DIR / "logs"

CONFIG_PATHS = {
    "model_yaml": ROOT / "research_v5/configs/model.yaml",
    "features_yaml": ROOT / "research_v5/configs/features.yaml",
    "sampling_yaml": ROOT / "research_v5/configs/sampling.yaml",
    "evaluation_yaml": ROOT / "research_v5/configs/evaluation.yaml",
    "lozo_eval_yaml": ROOT / "research_v5/configs/lozo_eval.yaml",
    "coordinate_ablation_yaml": ROOT / "research_v5/configs/coordinate_ablation.yaml",
    "split_manifest_json": ROOT / "research_v5/manifests/split_manifest.json",
}

INPUT_PATHS = {
    "sampling_v5_train": ROOT / "data/v5/sampling_v5_train.parquet",
    "sample_weights_v5": ROOT / "data/v5/sample_weights_v5.parquet",
    "background_eval_v5": ROOT / "data/v5/background_eval_v5.parquet",
    "feature_cube_v5": ROOT / "data/v5/feature_cube_v5.npz",
    "cell_static_v5": ROOT / "data/v5/cell_static_v5.parquet",
    "cell_zone_map_v5": ROOT / "data/v5/cell_zone_map_v5.parquet",
    "regional_weight_table_v5": ROOT / "data/v5/regional_weight_table_v5.parquet",
}


def ensure_dirs() -> None:
    for d in (ARTIFACTS_DIR, CHECKPOINTS_DIR, MANIFESTS_DIR, PREDICTIONS_DIR, RESULTS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def compute_all_hashes() -> tuple[dict[str, str], dict[str, str]]:
    cfg_h = {k: compute_sha256(p) for k, p in CONFIG_PATHS.items()}
    inp_h = {k: compute_sha256(p) for k, p in INPUT_PATHS.items()}
    return cfg_h, inp_h


def get_arm_features(arm_cfg: dict[str, Any], base_features: list[str]) -> list[str]:
    """Return exact ordered feature list for a coordinate_ablation.yaml arm."""
    if arm_cfg.get("feature_override"):
        return [str(c) for c in arm_cfg["feature_override"]]
    drop_set = set(str(c) for c in (arm_cfg.get("drop_features") or []))
    feats = [f for f in base_features if f not in drop_set]
    for extra in arm_cfg.get("extra_features") or []:
        if str(extra) not in feats:
            feats.append(str(extra))
    return feats


def verify_zone_map_and_static(zone_df: pd.DataFrame, static_path: Path) -> None:
    """Verify 4,694 eligible cells have single disjoint zone assignment and aligned coordinates."""
    if len(zone_df) != 4694 or zone_df["cell_id"].nunique() != 4694:
        raise ValueError(f"Expected 4694 unique cells in cell_zone_map_v5, got {len(zone_df)} / {zone_df['cell_id'].nunique()}")
    if zone_df["zone"].isna().any():
        raise ValueError("cell_zone_map_v5 has null zone assignments")
    static_df = pd.read_parquet(static_path, columns=["cell_id", "latitude", "longitude"])
    m = zone_df[["cell_id", "latitude", "longitude"]].merge(static_df, on="cell_id", suffixes=("_zm", "_st"))
    if len(m) != 4694:
        raise ValueError(f"cell_id mismatch between cell_zone_map_v5 and cell_static_v5: {len(m)}")
    if not (np.allclose(m["latitude_zm"], m["latitude_st"], atol=1e-5) and np.allclose(m["longitude_zm"], m["longitude_st"], atol=1e-5)):
        raise ValueError("Coordinate mismatch between cell_zone_map_v5 and cell_static_v5")


def compute_zone_exclusion(
    zone_df: pd.DataFrame,
    zone_name: str,
    zone_box: dict[str, Any],
    buffer_deg: float,
) -> dict[str, Any]:
    """Compute target zone cells and 0.5-deg bounding-box buffer exclusions."""
    in_zone = zone_df["zone"].astype(str) == zone_name
    in_box_buf = (
        zone_df["latitude"].between(float(zone_box["lat_min"]) - buffer_deg, float(zone_box["lat_max"]) + buffer_deg)
        & zone_df["longitude"].between(float(zone_box["lon_min"]) - buffer_deg, float(zone_box["lon_max"]) + buffer_deg)
    )
    excluded = in_zone | in_box_buf
    return {
        "zone_cells": set(zone_df.loc[in_zone, "cell_id"].astype(str)),
        "excluded_cells": set(zone_df.loc[excluded, "cell_id"].astype(str)),
        "zone_cells_count": int(in_zone.sum()),
        "buffer_only_cells_count": int((in_box_buf & ~in_zone).sum()),
        "excluded_cells_count": int(excluded.sum()),
        "remaining_cells_count": int((~excluded).sum()),
    }


def deterministic_stratified_sample(
    df: pd.DataFrame,
    max_rows: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministic proportional stratified sample preserving (fire_detected, stratum, year_month)."""
    if len(df) <= max_rows:
        return df.reset_index(drop=True)

    work = df.sort_values(["acq_date", "cell_id"]).reset_index(drop=True)
    ym = pd.to_datetime(work["acq_date"]).dt.to_period("M").astype(str)
    grp_key = work[TARGET_COL].astype(str) + "__" + work["stratum"].astype(str) + "__" + ym

    counts = grp_key.value_counts(sort=True)
    exact = counts.to_numpy(dtype=np.float64) * (float(max_rows) / float(len(work)))
    alloc = np.floor(exact).astype(np.int64)
    remainder = int(max_rows - alloc.sum())
    if remainder > 0:
        frac = exact - alloc
        top_idx = np.argsort(-frac, kind="mergesort")[:remainder]
        alloc[top_idx] += 1

    alloc_map = dict(zip(counts.index.tolist(), alloc.tolist()))
    rng = np.random.default_rng(int(seed))
    selected_indices: list[np.ndarray] = []
    # Iterate in sorted group key order for full determinism
    grouped = work.groupby(grp_key, sort=True).indices
    for k in sorted(grouped.keys()):
        idx = np.asarray(grouped[k], dtype=np.int64)
        n_take = int(alloc_map.get(k, 0))
        if n_take <= 0:
            continue
        if n_take >= len(idx):
            selected_indices.append(idx)
        else:
            chosen = rng.choice(idx, size=n_take, replace=False)
            selected_indices.append(np.sort(chosen))

    final_idx = np.sort(np.concatenate(selected_indices))
    sampled = work.iloc[final_idx].reset_index(drop=True)
    if len(sampled) != max_rows:
        raise RuntimeError(f"Stratified sample size mismatch: {len(sampled)} != {max_rows}")
    return sampled


def split_summary(df: pd.DataFrame) -> dict[str, Any]:
    if len(df) == 0:
        return {"n_rows": 0, "positives": 0, "controls": 0, "date_min": None, "date_max": None}
    dt = pd.to_datetime(df["acq_date"])
    pos = int((df[TARGET_COL] == 1).sum())
    neg = int((df[TARGET_COL] == 0).sum())
    return {
        "n_rows": int(len(df)),
        "positives": pos,
        "controls": neg,
        "date_min": str(dt.min().date()),
        "date_max": str(dt.max().date()),
    }


def is_valid_completed_manifest(
    manifest_path: Path,
    expected_cfg_hashes: dict[str, str],
    expected_inp_hashes: dict[str, str],
    expected_features: list[str],
) -> bool:
    if not manifest_path.exists():
        return False
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if m.get("status") != "COMPLETED":
            return False
        if m.get("config_hashes") != expected_cfg_hashes:
            return False
        if m.get("input_hashes") != expected_inp_hashes:
            return False
        if m.get("feature_list") != expected_features:
            return False
        art_p = ROOT / m["training"]["artifact_path"]
        if not art_p.exists() or compute_sha256(art_p) != m["training"]["artifact_sha256"]:
            return False
        for reg, pinfo in (m.get("prediction_files") or {}).items():
            pp = ROOT / pinfo["path"]
            if not pp.exists() or compute_sha256(pp) != pinfo["sha256"]:
                return False
        return True
    except Exception:
        return False


def paired_block_bootstrap_contrast(
    y_true: np.ndarray,
    p_arm: np.ndarray,
    p_ref: np.ndarray,
    block_ids: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_boot: int = 500,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Paired year-month x zone block-bootstrap for (arm - ref) ROC-AUC and AP contrasts."""
    y = np.asarray(y_true, dtype=np.int32)
    pa = np.asarray(p_arm, dtype=np.float64)
    pr = np.asarray(p_ref, dtype=np.float64)
    w_base = np.ones(len(y), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    _, block_idx = np.unique(np.asarray(block_ids).astype(str), return_inverse=True)
    n_blocks = int(block_idx.max()) + 1
    if n_blocks < 2:
        return {
            "valid": False,
            "reason": f"n_blocks={n_blocks} < 2",
            "n_blocks": n_blocks,
            "n_boot_requested": int(n_boot),
            "n_boot_valid": 0,
        }

    def _prep(scores: np.ndarray):
        order = np.argsort(-scores, kind="mergesort")
        ps = scores[order]
        ys = y[order].astype(np.float64)
        nys = 1.0 - ys
        ws = w_base[order]
        bs = block_idx[order]
        dist = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
        return ys, nys, ws, bs, dist

    ya, nya, wa, ba, da = _prep(pa)
    yr, nyr, wr, br, dr = _prep(pr)

    def _roc_ap(ys, nys, ws, bs, dist, counts):
        we = ws * counts[bs]
        tp = np.cumsum(ys * we)[dist]
        fp = np.cumsum(nys * we)[dist]
        tot_p = float(tp[-1])
        tot_n = float(fp[-1])
        if tot_p <= 0.0 or tot_n <= 0.0:
            return None
        tpr = np.r_[0.0, tp / tot_p]
        fpr = np.r_[0.0, fp / tot_n]
        roc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
        denom = tp + fp
        pos_d = denom > 0.0
        rec = tp[pos_d] / tot_p
        prec = tp[pos_d] / denom[pos_d]
        ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
        return roc, ap

    ones_b = np.ones(n_blocks, dtype=np.float64)
    pt_a = _roc_ap(ya, nya, wa, ba, da, ones_b)
    pt_r = _roc_ap(yr, nyr, wr, br, dr, ones_b)
    if pt_a is None or pt_r is None:
        return {
            "valid": False,
            "reason": "single_class_in_point_estimate",
            "n_blocks": n_blocks,
            "n_boot_requested": int(n_boot),
            "n_boot_valid": 0,
        }

    rng = np.random.default_rng(int(seed))
    d_roc: list[float] = []
    d_ap: list[float] = []
    for _ in range(int(n_boot)):
        counts = np.bincount(rng.integers(0, n_blocks, size=n_blocks), minlength=n_blocks).astype(np.float64)
        ra = _roc_ap(ya, nya, wa, ba, da, counts)
        rr = _roc_ap(yr, nyr, wr, br, dr, counts)
        if ra is not None and rr is not None:
            d_roc.append(ra[0] - rr[0])
            d_ap.append(ra[1] - rr[1])

    if not d_roc:
        return {
            "valid": False,
            "reason": "all_replicates_collapsed",
            "n_blocks": n_blocks,
            "n_boot_requested": int(n_boot),
            "n_boot_valid": 0,
        }

    alpha = (1.0 - float(confidence_level)) / 2.0
    ql, qh = 100.0 * alpha, 100.0 * (1.0 - alpha)
    roc_lo, roc_hi = np.percentile(d_roc, [ql, qh])
    ap_lo, ap_hi = np.percentile(d_ap, [ql, qh])
    return {
        "valid": True,
        "delta_roc_auc": float(pt_a[0] - pt_r[0]),
        "delta_roc_auc_ci_low": float(roc_lo),
        "delta_roc_auc_ci_high": float(roc_hi),
        "delta_pr_auc_ap": float(pt_a[1] - pt_r[1]),
        "delta_pr_auc_ci_low": float(ap_lo),
        "delta_pr_auc_ci_high": float(ap_hi),
        "arm_roc_auc": float(pt_a[0]),
        "ref_roc_auc": float(pt_r[0]),
        "arm_pr_auc_ap": float(pt_a[1]),
        "ref_pr_auc_ap": float(pt_r[1]),
        "n_blocks": int(n_blocks),
        "n_boot_requested": int(n_boot),
        "n_boot_valid": int(len(d_roc)),
    }


def safe_block_bootstrap(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    block_ids: np.ndarray,
    sample_weight: np.ndarray | None,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    try:
        res = block_bootstrap_auc_ci(
            y_true=y_true,
            y_prob=y_prob,
            block_ids=block_ids,
            sample_weight=sample_weight,
            n_boot=n_boot,
            seed=seed,
            confidence_level=0.95,
        )
        return {
            "valid": True,
            "roc_auc_ci_low": float(res["roc_auc_ci_low"]),
            "roc_auc_ci_high": float(res["roc_auc_ci_high"]),
            "pr_auc_ci_low": float(res["pr_auc_ci_low"]),
            "pr_auc_ci_high": float(res["pr_auc_ci_high"]),
            "n_blocks": int(res["n_blocks"]),
            "n_boot_requested": int(res["requested_replicates"]),
            "n_boot_valid": int(res["valid_replicates"]),
        }
    except Exception as exc:
        return {
            "valid": False,
            "reason": str(exc),
            "roc_auc_ci_low": float("nan"),
            "roc_auc_ci_high": float("nan"),
            "pr_auc_ci_low": float("nan"),
            "pr_auc_ci_high": float("nan"),
            "n_blocks": int(len(np.unique(block_ids))),
            "n_boot_requested": int(n_boot),
            "n_boot_valid": 0,
        }


def run_single_fit_and_eval(
    *,
    run_id: str,
    experiment_type: str,
    arm_id: str,
    held_out_zone: str | None,
    feature_names: list[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_bal_df: pd.DataFrame,
    test_bg_df: pd.DataFrame,
    zone_df: pd.DataFrame,
    zone_lookup: dict[str, str],
    base_model_cfg: dict[str, Any],
    eval_cfg: dict[str, Any],
    cfg_hashes: dict[str, str],
    inp_hashes: dict[str, str],
    spatial_info: dict[str, Any],
    sampling_info: dict[str, Any],
    reuse_artifact_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Execute or resume a single model fit, calibration, threshold freeze, and test scoring."""
    manifest_path = MANIFESTS_DIR / f"{run_id}.json"
    if not force and is_valid_completed_manifest(manifest_path, cfg_hashes, inp_hashes, feature_names):
        logger.info(f"[SKIP] Valid completed manifest found for {run_id}")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    logger.info(f"[RUN] {run_id} | features={len(feature_names)} | train={len(train_df):,} | val={len(val_df):,} | cal={len(cal_df):,}")

    # Verify chronological isolation
    for name, df_sp, exp_sp in (("train", train_df, "train"), ("val", val_df, "val"), ("cal", cal_df, "cal"), ("test_bal", test_bal_df, "test"), ("test_bg", test_bg_df, "test")):
        sp_check = assign_split(df_sp["acq_date"])
        if (sp_check != exp_sp).any():
            raise ValueError(f"{run_id}: {name} contains dates outside {exp_sp}")

    # Verify spatial isolation if LOZO
    if held_out_zone is not None:
        excl = spatial_info["excluded_cells_set"]
        zcells = spatial_info["zone_cells_set"]
        for name, df_sp in (("train", train_df), ("val", val_df), ("cal", cal_df)):
            if df_sp["cell_id"].astype(str).isin(excl).any():
                raise ValueError(f"{run_id}: {name} contains held-out or buffered cells!")
        for name, df_sp in (("test_bal", test_bal_df), ("test_bg", test_bg_df)):
            if not df_sp["cell_id"].astype(str).isin(zcells).all():
                raise ValueError(f"{run_id}: {name} contains cells outside held-out zone {held_out_zone}!")

    # Train or reuse
    if reuse_artifact_path is not None:
        artifact = load_model_artifact(reuse_artifact_path)
        if list(artifact.get("feature_names") or []) != feature_names:
            raise ValueError(f"Cannot reuse {reuse_artifact_path}: feature_names mismatch")
        meta = artifact.get("metadata") or {}
        art_path = reuse_artifact_path
        train_res = {
            "artifact_path": str(art_path.relative_to(ROOT)),
            "artifact_sha256": compute_sha256(art_path),
            "reused_from": str(reuse_artifact_path.relative_to(ROOT)),
            "device_used": meta.get("device_used", "cuda"),
            "train_matrix_type": meta.get("train_matrix_type", "QuantileDMatrix"),
            "best_iteration": meta.get("best_iteration"),
            "best_score": meta.get("best_score"),
            "fit_seconds": meta.get("train_seconds", 0.0),
        }
    else:
        art_path = ARTIFACTS_DIR / f"{run_id}.pkl"
        ckpt_dir = CHECKPOINTS_DIR / run_id
        cfg = copy.deepcopy(base_model_cfg)
        cfg["artifact_path"] = str(art_path)
        cfg["checkpoint_dir"] = str(ckpt_dir)
        cfg.setdefault("checkpointing", {})["checkpoint_dir"] = str(ckpt_dir)
        cfg["checkpointing"]["checkpoint_prefix"] = run_id

        X_tr = materialize_features(train_df[list(KEY_COLS)], feature_names=feature_names)
        X_va = materialize_features(val_df[list(KEY_COLS)], feature_names=feature_names)

        # Compute w_total = w_sampling * w_regional from allowed training rows only
        if held_out_zone is None:
            w_reg_table = pd.read_parquet(INPUT_PATHS["regional_weight_table_v5"])
        else:
            w_reg_table = build_regional_weight_table(train_df, zone_df)
        w_tr = compute_total_weights(train_df, train_df["w_sampling"], zone_map=zone_df, weight_table=w_reg_table)
        w_va = np.asarray(val_df["w_sampling"], dtype=np.float32)

        y_tr = train_df[TARGET_COL].to_numpy(dtype=np.float32)
        y_va = val_df[TARGET_COL].to_numpy(dtype=np.float32)

        gpu_info = detect_gpu_support()
        use_gpu = bool(gpu_info["cuda_ready"])

        res = train_v5_model(
            cfg=cfg,
            X_train=X_tr,
            y_train=y_tr,
            w_train=w_tr,
            X_val=X_va,
            y_val=y_va,
            w_val=w_va,
            feature_names=feature_names,
            resume=False,
            use_gpu=use_gpu,
            metadata_extra={"run_id": run_id, "arm_id": arm_id, "held_out_zone": held_out_zone},
        )
        del X_tr, X_va, y_tr, y_va, w_tr, w_va
        gc.collect()
        artifact = load_model_artifact(art_path)
        train_res = {
            "artifact_path": str(art_path.relative_to(ROOT)),
            "artifact_sha256": compute_sha256(art_path),
            "reused_from": None,
            "device_used": res["device_used"],
            "train_matrix_type": res["train_matrix_type"],
            "best_iteration": res["best_iteration"],
            "best_score": res["best_score"],
            "fit_seconds": res["train_seconds"],
        }

    # Calibration on cal_df
    X_cal = materialize_features(cal_df[list(KEY_COLS)], feature_names=feature_names)
    raw_cal = predict_raw_scores(artifact, X_cal)
    y_cal = cal_df[TARGET_COL].to_numpy(dtype=np.int32)
    del X_cal
    gc.collect()

    cal_cfg = eval_cfg["calibration"]
    cal_res = fit_and_select_calibrator(
        y_cal=y_cal,
        raw_cal=raw_cal,
        methods=cal_cfg.get("methods_candidate_on_cal", ["isotonic", "platt"]),
        selection_metric=cal_cfg.get("selection_metric_on_cal", "brier"),
        n_bins=int(cal_cfg.get("ece_bins", 10)),
    )
    winner = cal_res["winner_method"]

    # Thresholds on calibrated val_df
    X_va_eval = materialize_features(val_df[list(KEY_COLS)], feature_names=feature_names)
    raw_va = predict_raw_scores(artifact, X_va_eval)
    cal_va = apply_calibrator(cal_res, raw_va)
    y_va_eval = val_df[TARGET_COL].to_numpy(dtype=np.int32)
    del X_va_eval
    gc.collect()

    thr_cfg = eval_cfg["threshold_selection"]
    thr_res = select_thresholds_on_val(
        y_val=y_va_eval,
        cal_probs_val=cal_va,
        min_precision=float(thr_cfg.get("min_precision", 0.85)),
    )

    # Evaluate test regimes & save predictions
    boot_cfg = eval_cfg["bootstrap"]
    n_boot = int(boot_cfg.get("iterations", 500))
    boot_seed = int(boot_cfg.get("seed", 42))

    eval_records: list[dict[str, Any]] = []
    pred_files: dict[str, dict[str, Any]] = {}

    for regime_name, df_te, w_col in (
        ("balanced_1to1", test_bal_df, "w_sampling"),
        ("prevalence_background", test_bg_df, "w_eval"),
    ):
        X_te = materialize_features(df_te[list(KEY_COLS)], feature_names=feature_names)
        raw_te = predict_raw_scores(artifact, X_te)
        cal_te = apply_calibrator(cal_res, raw_te)
        y_te = df_te[TARGET_COL].to_numpy(dtype=np.int32)
        w_te = df_te[w_col].to_numpy(dtype=np.float64)
        zones_te = df_te["cell_id"].astype(str).map(zone_lookup).fillna("Other_Mainland_India").to_numpy()
        blocks = build_year_month_zone_blocks(df_te["acq_date"], zones_te)
        del X_te
        gc.collect()

        if not (np.isfinite(raw_te).all() and np.isfinite(cal_te).all()):
            raise ValueError(f"{run_id} {regime_name}: non-finite predictions detected")

        ci_res = safe_block_bootstrap(y_te, cal_te, blocks, w_te, n_boot=n_boot, seed=boot_seed)
        prev_w = float(np.average(y_te, weights=w_te))

        pred_df = pd.DataFrame({
            "cell_id": df_te["cell_id"].astype(str).to_numpy(),
            "acq_date": pd.to_datetime(df_te["acq_date"]).dt.normalize(),
            "zone": zones_te,
            "held_out_zone": held_out_zone if held_out_zone is not None else "NONE",
            "arm_id": arm_id,
            "dataset_regime": regime_name,
            "fire_detected": y_te,
            "raw_score": raw_te.astype(np.float64),
            "cal_score": cal_te.astype(np.float64),
            "weight": w_te,
            "model_id": run_id,
            "calibration_method": winner,
            "thr_balanced": float(thr_res["thr_balanced"]),
            "thr_high_prec": float(thr_res["thr_high_prec"]),
        })
        pred_p = PREDICTIONS_DIR / f"{run_id}_{regime_name}.parquet"
        pred_df.to_parquet(pred_p, index=False)
        pred_files[regime_name] = {
            "path": str(pred_p.relative_to(ROOT)),
            "sha256": compute_sha256(pred_p),
            "n_rows": int(len(pred_df)),
        }

        for tname, tval in (("thr_balanced", thr_res["thr_balanced"]), ("thr_high_prec", thr_res["thr_high_prec"])):
            m = compute_classification_metrics(y_te, cal_te, tval, sample_weight=w_te)
            if m["tp"] + m["fp"] + m["fn"] + m["tn"] != m["n_rows"]:
                raise RuntimeError(f"Confusion sum mismatch for {run_id} {regime_name} {tname}")
            eval_records.append({
                "run_id": run_id,
                "experiment_type": experiment_type,
                "arm_id": arm_id,
                "held_out_zone": held_out_zone if held_out_zone is not None else "NONE",
                "dataset_regime": regime_name,
                "calibration_method": winner,
                "threshold_name": tname,
                "threshold_value": float(tval),
                "high_prec_achievable": bool(thr_res["high_prec_achievable"]),
                "n_rows": m["n_rows"],
                "positives": m["positives"],
                "controls": m["controls"],
                "prevalence_weighted": prev_w,
                "roc_auc": m["roc_auc"],
                "roc_auc_ci_low": ci_res["roc_auc_ci_low"],
                "roc_auc_ci_high": ci_res["roc_auc_ci_high"],
                "pr_auc_ap": m["pr_auc_ap"],
                "pr_auc_ci_low": ci_res["pr_auc_ci_low"],
                "pr_auc_ci_high": ci_res["pr_auc_ci_high"],
                "brier": m["brier"],
                "ece_uniform10": m["ece_uniform10"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "fpr": m["fpr"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tn": m["tn"],
                "n_blocks": ci_res["n_blocks"],
                "n_boot_requested": ci_res["n_boot_requested"],
                "n_boot_valid": ci_res["n_boot_valid"],
                "ci_valid": ci_res["valid"],
                "feature_count": len(feature_names),
                "best_iteration": train_res["best_iteration"],
                "fit_seconds": train_res["fit_seconds"],
                "device_used": train_res["device_used"],
            })

    # Strip non-serializable sets from spatial_info before writing manifest
    spatial_serial = {k: v for k, v in spatial_info.items() if not isinstance(v, set)}
    manifest = {
        "status": "COMPLETED",
        "run_id": run_id,
        "experiment_type": experiment_type,
        "arm_id": arm_id,
        "held_out_zone": held_out_zone,
        "seed": int(base_model_cfg.get("seed", 42)),
        "config_hashes": cfg_hashes,
        "input_hashes": inp_hashes,
        "feature_list": feature_names,
        "feature_count": len(feature_names),
        "splits": {
            "train": split_summary(train_df),
            "val": split_summary(val_df),
            "cal": split_summary(cal_df),
            "test_balanced": split_summary(test_bal_df),
            "test_background": split_summary(test_bg_df),
        },
        "spatial_isolation": spatial_serial,
        "sampling": sampling_info,
        "training": train_res,
        "calibration": {
            "winner_method": winner,
            "cal_comparison": cal_res["cal_comparison"],
            "cal_raw_baseline": cal_res["cal_raw_baseline"],
        },
        "thresholds": {
            "thr_balanced": float(thr_res["thr_balanced"]),
            "thr_high_prec": float(thr_res["thr_high_prec"]),
            "high_prec_achievable": bool(thr_res["high_prec_achievable"]),
        },
        "evaluation_records": eval_records,
        "prediction_files": pred_files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    del artifact
    gc.collect()
    return manifest


def aggregate_and_save_results(
    lozo_manifests: list[dict[str, Any]],
    chrono_manifests: list[dict[str, Any]],
    ablation_lozo_manifests: list[dict[str, Any]],
    eval_cfg: dict[str, Any],
    lozo_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Build all experiment CSVs, pooled predictions, and paired block-bootstrap contrasts."""
    boot_cfg = eval_cfg["bootstrap"]
    n_boot = int(boot_cfg.get("iterations", 500))
    seed = int(boot_cfg.get("seed", 42))

    # 1. LOZO A0 results + comparison vs nationwide regional_metrics.csv
    lozo_rows: list[dict[str, Any]] = []
    for m in lozo_manifests:
        sp = m["spatial_isolation"]
        sa = m["sampling"]
        for r in m["evaluation_records"]:
            row = dict(r)
            row.update({
                "zone_cells": sp["zone_cells_count"],
                "buffer_only_cells": sp["buffer_only_cells_count"],
                "excluded_cells": sp["excluded_cells_count"],
                "train_eligible_pool": sa["eligible_train_pool_rows"],
                "train_actual_rows": sa["actual_train_rows"],
            })
            lozo_rows.append(row)
    lozo_df = pd.DataFrame(lozo_rows)
    lozo_df.to_csv(RESULTS_DIR / "lozo_results.csv", index=False)

    # LOZO vs nationwide regional comparison (using thr_balanced as in regional_metrics.csv)
    reg_df = pd.read_csv(ROOT / "research_v5/results/regional_metrics.csv")
    lozo_bal_thr = lozo_df[lozo_df["threshold_name"] == "thr_balanced"].copy()
    comp = lozo_bal_thr.merge(
        reg_df[["zone", "dataset_regime", "n_rows", "positives", "controls", "roc_auc", "pr_auc_ap"]],
        left_on=["held_out_zone", "dataset_regime", "n_rows", "positives", "controls"],
        right_on=["zone", "dataset_regime", "n_rows", "positives", "controls"],
        how="left",
        suffixes=("_lozo", "_regional"),
    )
    comp["v2_lozo_roc_auc_historical"] = comp["held_out_zone"].map(
        lambda z: float(lozo_cfg["zones"][z]["v2_lozo_roc_auc"])
    )
    comp_out = pd.DataFrame({
        "zone": comp["held_out_zone"],
        "dataset_regime": comp["dataset_regime"],
        "n_rows": comp["n_rows"],
        "positives": comp["positives"],
        "controls": comp["controls"],
        "v5_lozo_roc_auc": comp["roc_auc_lozo"],
        "v5_lozo_ci_low": comp["roc_auc_ci_low"],
        "v5_lozo_ci_high": comp["roc_auc_ci_high"],
        "v5_lozo_pr_auc_ap": comp["pr_auc_ap_lozo"],
        "v5_regional_roc_auc": comp["roc_auc_regional"],
        "v5_regional_pr_auc_ap": comp["pr_auc_ap_regional"],
        "delta_lozo_minus_regional_auc": comp["roc_auc_lozo"] - comp["roc_auc_regional"],
        "delta_lozo_minus_regional_ap": comp["pr_auc_ap_lozo"] - comp["pr_auc_ap_regional"],
        "v2_lozo_roc_auc_historical": comp["v2_lozo_roc_auc_historical"],
    })
    comp_out.to_csv(RESULTS_DIR / "lozo_vs_regional_comparison.csv", index=False)

    # Combined LOZO A0 predictions parquet
    lozo_pred_frames = [
        pd.read_parquet(ROOT / m["prediction_files"][reg]["path"])
        for m in lozo_manifests
        for reg in ("balanced_1to1", "prevalence_background")
    ]
    pd.concat(lozo_pred_frames, ignore_index=True).to_parquet(PREDICTIONS_DIR / "lozo_predictions.parquet", index=False)

    # 2. Chronological ablation results
    chrono_rows = [r for m in chrono_manifests for r in m["evaluation_records"]]
    chrono_df = pd.DataFrame(chrono_rows)
    chrono_df.to_csv(RESULTS_DIR / "ablation_chrono_results.csv", index=False)

    # 3. LOZO ablation per-fold results + summary (unweighted mean/range + pooled)
    abl_lozo_rows: list[dict[str, Any]] = []
    for m in ablation_lozo_manifests:
        sp = m["spatial_isolation"]
        sa = m["sampling"]
        for r in m["evaluation_records"]:
            row = dict(r)
            row.update({
                "zone_cells": sp["zone_cells_count"],
                "buffer_only_cells": sp["buffer_only_cells_count"],
                "excluded_cells": sp["excluded_cells_count"],
                "train_eligible_pool": sa["eligible_train_pool_rows"],
                "train_actual_rows": sa["actual_train_rows"],
            })
            abl_lozo_rows.append(row)
    abl_lozo_df = pd.DataFrame(abl_lozo_rows)
    abl_lozo_df.to_csv(RESULTS_DIR / "ablation_lozo_results.csv", index=False)

    # Pooled LOZO summary per arm x regime
    arms_order = []
    for m in chrono_manifests:
        if m["arm_id"] not in arms_order:
            arms_order.append(m["arm_id"])

    summary_rows: list[dict[str, Any]] = []
    pooled_preds_by_arm_reg: dict[tuple[str, str], pd.DataFrame] = {}

    for arm_id in arms_order:
        arm_manifests = [m for m in ablation_lozo_manifests if m["arm_id"] == arm_id]
        for reg in ("balanced_1to1", "prevalence_background"):
            sub = abl_lozo_df[(abl_lozo_df["arm_id"] == arm_id) & (abl_lozo_df["dataset_regime"] == reg) & (abl_lozo_df["threshold_name"] == "thr_balanced")]
            pf = pd.concat([pd.read_parquet(ROOT / m["prediction_files"][reg]["path"]) for m in arm_manifests], ignore_index=True)
            pf = pf.sort_values(["acq_date", "cell_id"]).reset_index(drop=True)
            pooled_preds_by_arm_reg[(arm_id, reg)] = pf

            y_p = pf["fire_detected"].to_numpy(dtype=np.int32)
            s_p = pf["cal_score"].to_numpy(dtype=np.float64)
            w_p = pf["weight"].to_numpy(dtype=np.float64)
            bl_p = build_year_month_zone_blocks(pf["acq_date"], pf["zone"])
            ci_p = safe_block_bootstrap(y_p, s_p, bl_p, w_p, n_boot=n_boot, seed=seed)
            m_p = compute_classification_metrics(y_p, s_p, 0.5, sample_weight=w_p)
            summary_rows.append({
                "arm_id": arm_id,
                "dataset_regime": reg,
                "n_zones": int(len(sub)),
                "unweighted_mean_roc_auc": float(sub["roc_auc"].mean()),
                "min_roc_auc": float(sub["roc_auc"].min()),
                "max_roc_auc": float(sub["roc_auc"].max()),
                "unweighted_mean_pr_auc_ap": float(sub["pr_auc_ap"].mean()),
                "min_pr_auc_ap": float(sub["pr_auc_ap"].min()),
                "max_pr_auc_ap": float(sub["pr_auc_ap"].max()),
                "pooled_roc_auc": m_p["roc_auc"],
                "pooled_roc_auc_ci_low": ci_p["roc_auc_ci_low"],
                "pooled_roc_auc_ci_high": ci_p["roc_auc_ci_high"],
                "pooled_pr_auc_ap": m_p["pr_auc_ap"],
                "pooled_pr_auc_ci_low": ci_p["pr_auc_ci_low"],
                "pooled_pr_auc_ci_high": ci_p["pr_auc_ci_high"],
                "pooled_n_rows": m_p["n_rows"],
                "pooled_positives": m_p["positives"],
                "pooled_controls": m_p["controls"],
                "pooled_n_blocks": ci_p["n_blocks"],
                "pooled_n_boot_valid": ci_p["n_boot_valid"],
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_DIR / "ablation_lozo_summary.csv", index=False)

    # 4. Paired block-bootstrap contrasts (A1-A0, A3-A0, A2-A0)
    contrast_rows: list[dict[str, Any]] = []
    ref_arm = "A0_env_only_principal"
    comp_arms = [a for a in arms_order if a != ref_arm]

    # 4a. Chronological paired contrasts
    chrono_by_arm = {m["arm_id"]: m for m in chrono_manifests}
    for reg in ("balanced_1to1", "prevalence_background"):
        ref_df = pd.read_parquet(ROOT / chrono_by_arm[ref_arm]["prediction_files"][reg]["path"]).sort_values(["acq_date", "cell_id"]).reset_index(drop=True)
        for arm_id in comp_arms:
            arm_df = pd.read_parquet(ROOT / chrono_by_arm[arm_id]["prediction_files"][reg]["path"]).sort_values(["acq_date", "cell_id"]).reset_index(drop=True)
            assert (ref_df["cell_id"] == arm_df["cell_id"]).all() and (ref_df["acq_date"] == arm_df["acq_date"]).all()
            bl = build_year_month_zone_blocks(ref_df["acq_date"], ref_df["zone"])
            c = paired_block_bootstrap_contrast(
                ref_df["fire_detected"].to_numpy(dtype=np.int32),
                arm_df["cal_score"].to_numpy(dtype=np.float64),
                ref_df["cal_score"].to_numpy(dtype=np.float64),
                bl,
                sample_weight=ref_df["weight"].to_numpy(dtype=np.float64),
                n_boot=n_boot,
                seed=seed,
            )
            contrast_rows.append({
                "scope": "chronological",
                "zone": "ALL_MAINLAND",
                "dataset_regime": reg,
                "contrast": f"{arm_id} - {ref_arm}",
                "arm_id": arm_id,
                "ref_arm_id": ref_arm,
                "n_rows": int(len(ref_df)),
                "positives": int((ref_df["fire_detected"] == 1).sum()),
                "controls": int((ref_df["fire_detected"] == 0).sum()),
                **c,
            })

    # 4b. LOZO pooled & per-zone paired contrasts
    for reg in ("balanced_1to1", "prevalence_background"):
        ref_pool = pooled_preds_by_arm_reg[(ref_arm, reg)]
        for arm_id in comp_arms:
            arm_pool = pooled_preds_by_arm_reg[(arm_id, reg)]
            assert (ref_pool["cell_id"] == arm_pool["cell_id"]).all() and (ref_pool["acq_date"] == arm_pool["acq_date"]).all()
            bl_p = build_year_month_zone_blocks(ref_pool["acq_date"], ref_pool["zone"])
            c_p = paired_block_bootstrap_contrast(
                ref_pool["fire_detected"].to_numpy(dtype=np.int32),
                arm_pool["cal_score"].to_numpy(dtype=np.float64),
                ref_pool["cal_score"].to_numpy(dtype=np.float64),
                bl_p,
                sample_weight=ref_pool["weight"].to_numpy(dtype=np.float64),
                n_boot=n_boot,
                seed=seed,
            )
            contrast_rows.append({
                "scope": "lozo_pooled",
                "zone": "POOLED_6_ZONES",
                "dataset_regime": reg,
                "contrast": f"{arm_id} - {ref_arm}",
                "arm_id": arm_id,
                "ref_arm_id": ref_arm,
                "n_rows": int(len(ref_pool)),
                "positives": int((ref_pool["fire_detected"] == 1).sum()),
                "controls": int((ref_pool["fire_detected"] == 0).sum()),
                **c_p,
            })
            for zname in lozo_cfg["zones"].keys():
                rz = ref_pool[ref_pool["held_out_zone"] == zname]
                az = arm_pool[arm_pool["held_out_zone"] == zname]
                bl_z = build_year_month_zone_blocks(rz["acq_date"], rz["zone"])
                c_z = paired_block_bootstrap_contrast(
                    rz["fire_detected"].to_numpy(dtype=np.int32),
                    az["cal_score"].to_numpy(dtype=np.float64),
                    rz["cal_score"].to_numpy(dtype=np.float64),
                    bl_z,
                    sample_weight=rz["weight"].to_numpy(dtype=np.float64),
                    n_boot=n_boot,
                    seed=seed,
                )
                contrast_rows.append({
                    "scope": "lozo_per_zone",
                    "zone": zname,
                    "dataset_regime": reg,
                    "contrast": f"{arm_id} - {ref_arm}",
                    "arm_id": arm_id,
                    "ref_arm_id": ref_arm,
                    "n_rows": int(len(rz)),
                    "positives": int((rz["fire_detected"] == 1).sum()),
                    "controls": int((rz["fire_detected"] == 0).sum()),
                    **c_z,
                })

    contrast_df = pd.DataFrame(contrast_rows)
    contrast_df.to_csv(RESULTS_DIR / "ablation_paired_contrasts.csv", index=False)

    exp_summary = {
        "status": "EXPERIMENTS_COMPLETE",
        "lozo_folds_completed": len(lozo_manifests),
        "chrono_arms_completed": len(chrono_manifests),
        "ablation_lozo_fits_completed": len(ablation_lozo_manifests),
        "results_files": sorted(str(p.relative_to(ROOT)) for p in RESULTS_DIR.glob("*.csv")),
    }
    (RESULTS_DIR / "experiment_summary.json").write_text(json.dumps(exp_summary, indent=2), encoding="utf-8")
    return exp_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run V5 LOZO and coordinate/fire-history ablation experiments.")
    parser.add_argument("--stage", choices=["all", "lozo", "ablation_chrono", "ablation_lozo", "summarize", "refresh_ci"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    ensure_dirs()
    logger.add(LOGS_DIR / "run_experiments.log", rotation="10 MB", level="INFO")
    verify_zero_split_overlap()

    cfg_hashes, inp_hashes = compute_all_hashes()
    base_model_cfg = load_model_config(CONFIG_PATHS["model_yaml"])
    eval_cfg = load_evaluation_config(CONFIG_PATHS["evaluation_yaml"])
    lozo_cfg = yaml.safe_load(CONFIG_PATHS["lozo_eval_yaml"].read_text(encoding="utf-8"))
    abl_cfg = yaml.safe_load(CONFIG_PATHS["coordinate_ablation_yaml"].read_text(encoding="utf-8"))
    base_features = get_feature_names(CONFIG_PATHS["features_yaml"])

    zone_df = load_cell_zone_map(INPUT_PATHS["cell_zone_map_v5"])
    verify_zone_map_and_static(zone_df, INPUT_PATHS["cell_static_v5"])
    zone_lookup = dict(zip(zone_df["cell_id"].astype(str), zone_df["zone"].astype(str)))

    buffer_deg = float(lozo_cfg["spatial_cv_protocol"]["spatial_buffer_deg"])
    max_train_rows = int(lozo_cfg["spatial_cv_protocol"]["matched_max_train_rows_per_fold"])
    seed = int(lozo_cfg["spatial_cv_protocol"]["random_seed"])

    if args.dry_run:
        logger.info("Dry-run: verified 4694 cells, config/input hashes, and arm feature lists.")
        for arm in abl_cfg["arms"]:
            f = get_arm_features(arm, base_features)
            logger.info(f"Arm {arm['arm_id']}: {len(f)} features")
        for z, b in lozo_cfg["zones"].items():
            ex = compute_zone_exclusion(zone_df, z, b, buffer_deg)
            logger.info(f"Zone {z}: zone={ex['zone_cells_count']}, buf_only={ex['buffer_only_cells_count']}, excl={ex['excluded_cells_count']}, remain={ex['remaining_cells_count']}")
        return 0

    if args.stage == "refresh_ci":
        n_boot = int(eval_cfg["bootstrap"]["iterations"])
        bseed = int(eval_cfg["bootstrap"]["seed"])
        for mp in sorted(MANIFESTS_DIR.glob("*.json")):
            m = json.loads(mp.read_text(encoding="utf-8"))
            ci_by_reg: dict[str, dict[str, Any]] = {}
            for reg in ("balanced_1to1", "prevalence_background"):
                pf = pd.read_parquet(ROOT / m["prediction_files"][reg]["path"])
                bl = build_year_month_zone_blocks(pf["acq_date"], pf["zone"])
                ci_by_reg[reg] = safe_block_bootstrap(
                    pf["fire_detected"].to_numpy(dtype=np.int32),
                    pf["cal_score"].to_numpy(dtype=np.float64),
                    bl,
                    pf["weight"].to_numpy(dtype=np.float64),
                    n_boot=n_boot,
                    seed=bseed,
                )
            for rec in m["evaluation_records"]:
                ci = ci_by_reg[rec["dataset_regime"]]
                rec["roc_auc_ci_low"] = ci["roc_auc_ci_low"]
                rec["roc_auc_ci_high"] = ci["roc_auc_ci_high"]
                rec["pr_auc_ci_low"] = ci["pr_auc_ci_low"]
                rec["pr_auc_ci_high"] = ci["pr_auc_ci_high"]
                rec["n_blocks"] = ci["n_blocks"]
                rec["n_boot_requested"] = ci["n_boot_requested"]
                rec["n_boot_valid"] = ci["n_boot_valid"]
                rec["ci_valid"] = ci["valid"]
            mp.write_text(json.dumps(m, indent=2), encoding="utf-8")

        lozo_m = [json.loads((MANIFESTS_DIR / f"lozo_{z}_A0_env_only_principal.json").read_text(encoding="utf-8")) for z in lozo_cfg["zones"].keys()]
        chrono_m = [json.loads((MANIFESTS_DIR / f"chrono_{a['arm_id']}.json").read_text(encoding="utf-8")) for a in abl_cfg["arms"]]
        abl_lozo_m = [json.loads((MANIFESTS_DIR / f"lozo_{z}_{a['arm_id']}.json").read_text(encoding="utf-8")) for a in abl_cfg["arms"] for z in lozo_cfg["zones"].keys()]
        summary = aggregate_and_save_results(lozo_m, chrono_m, abl_lozo_m, eval_cfg, lozo_cfg)
        logger.info(f"Refreshed CIs and summary: {json.dumps(summary)}")
        return 0

    # Load base split tables once
    train_all = pd.read_parquet(
        INPUT_PATHS["sampling_v5_train"],
        columns=["cell_id", "acq_date", TARGET_COL, "split", "stratum", "w_sampling"],
    )
    train_all["cell_id"] = train_all["cell_id"].astype(str)
    train_all["acq_date"] = pd.to_datetime(train_all["acq_date"]).dt.normalize()

    sw_all = pd.read_parquet(
        INPUT_PATHS["sample_weights_v5"],
        columns=["cell_id", "acq_date", TARGET_COL, "split", "dataset_regime", "w_sampling"],
        filters=[("dataset_regime", "==", "balanced_1to1")],
    )
    sw_all["cell_id"] = sw_all["cell_id"].astype(str)
    sw_all["acq_date"] = pd.to_datetime(sw_all["acq_date"]).dt.normalize()
    val_all = sw_all[sw_all["split"] == "val"].reset_index(drop=True)
    cal_all = sw_all[sw_all["split"] == "cal"].reset_index(drop=True)
    test_bal_all = sw_all[sw_all["split"] == "test"].reset_index(drop=True)
    del sw_all
    gc.collect()

    bg_all = pd.read_parquet(
        INPUT_PATHS["background_eval_v5"],
        columns=["cell_id", "acq_date", TARGET_COL, "split", "w_eval"],
        filters=[("split", "==", "test")],
    )
    bg_all["cell_id"] = bg_all["cell_id"].astype(str)
    bg_all["acq_date"] = pd.to_datetime(bg_all["acq_date"]).dt.normalize()

    # Precompute LOZO fold datasets deterministically so all arms A0-A3 use identical rows
    fold_cache: dict[str, dict[str, Any]] = {}
    for zname, zbox in lozo_cfg["zones"].items():
        ex = compute_zone_exclusion(zone_df, zname, zbox, buffer_deg)
        excl_set = ex["excluded_cells"]
        z_set = ex["zone_cells"]

        tr_pool = train_all[~train_all["cell_id"].isin(excl_set)].reset_index(drop=True)
        eligible_pool_n = len(tr_pool)
        tr_fold = deterministic_stratified_sample(tr_pool, max_rows=max_train_rows, seed=seed)
        del tr_pool

        fold_cache[zname] = {
            "train_df": tr_fold,
            "val_df": val_all[~val_all["cell_id"].isin(excl_set)].reset_index(drop=True),
            "cal_df": cal_all[~cal_all["cell_id"].isin(excl_set)].reset_index(drop=True),
            "test_bal_df": test_bal_all[test_bal_all["cell_id"].isin(z_set)].reset_index(drop=True),
            "test_bg_df": bg_all[bg_all["cell_id"].isin(z_set)].reset_index(drop=True),
            "spatial_info": {
                "held_out_zone": zname,
                "buffer_deg": buffer_deg,
                "geometric_rule": "zone_membership_or_bounding_box_plus_0.5deg_buffer",
                "zone_cells_count": ex["zone_cells_count"],
                "buffer_only_cells_count": ex["buffer_only_cells_count"],
                "excluded_cells_count": ex["excluded_cells_count"],
                "remaining_cells_count": ex["remaining_cells_count"],
                "verified_zero_excluded_in_train_val_cal": True,
                "verified_test_only_in_target_zone": True,
                "zone_cells_set": z_set,
                "excluded_cells_set": excl_set,
            },
            "sampling_info": {
                "capped": eligible_pool_n > max_train_rows,
                "max_train_rows_cap": max_train_rows,
                "eligible_train_pool_rows": eligible_pool_n,
                "actual_train_rows": int(len(tr_fold)),
                "sampling_method": "deterministic_proportional_stratified_by_class_stratum_year_month_seed42" if eligible_pool_n > max_train_rows else "full_eligible_pool",
                "weight_policy": "w_total = w_sampling * w_regional_fold",
            },
        }

    lozo_manifests: list[dict[str, Any]] = []
    chrono_manifests: list[dict[str, Any]] = []
    ablation_lozo_manifests: list[dict[str, Any]] = []

    a0_arm = abl_cfg["arms"][0]
    a0_feats = get_arm_features(a0_arm, base_features)

    # Stage 1: LOZO A0 (6 folds)
    if args.stage in ("all", "lozo", "ablation_lozo", "summarize"):
        for zname in lozo_cfg["zones"].keys():
            fc = fold_cache[zname]
            run_id = f"lozo_{zname}_{a0_arm['arm_id']}"
            m = run_single_fit_and_eval(
                run_id=run_id,
                experiment_type="lozo",
                arm_id=a0_arm["arm_id"],
                held_out_zone=zname,
                feature_names=a0_feats,
                train_df=fc["train_df"],
                val_df=fc["val_df"],
                cal_df=fc["cal_df"],
                test_bal_df=fc["test_bal_df"],
                test_bg_df=fc["test_bg_df"],
                zone_df=zone_df,
                zone_lookup=zone_lookup,
                base_model_cfg=base_model_cfg,
                eval_cfg=eval_cfg,
                cfg_hashes=cfg_hashes,
                inp_hashes=inp_hashes,
                spatial_info=fc["spatial_info"],
                sampling_info=fc["sampling_info"],
                force=args.force,
            )
            lozo_manifests.append(m)
            ablation_lozo_manifests.append(m)

    # Stage 2: Chronological Ablation (A0 reused from frozen v5_model.pkl, A1-A3 fit)
    if args.stage in ("all", "ablation_chrono", "summarize"):
        frozen_v5 = ROOT / "research_v5/artifacts/v5_model.pkl"
        for arm in abl_cfg["arms"]:
            arm_id = arm["arm_id"]
            feats = get_arm_features(arm, base_features)
            run_id = f"chrono_{arm_id}"
            reuse_p = frozen_v5 if arm_id == "A0_env_only_principal" else None
            m = run_single_fit_and_eval(
                run_id=run_id,
                experiment_type="chrono_ablation",
                arm_id=arm_id,
                held_out_zone=None,
                feature_names=feats,
                train_df=train_all,
                val_df=val_all,
                cal_df=cal_all,
                test_bal_df=test_bal_all,
                test_bg_df=bg_all,
                zone_df=zone_df,
                zone_lookup=zone_lookup,
                base_model_cfg=base_model_cfg,
                eval_cfg=eval_cfg,
                cfg_hashes=cfg_hashes,
                inp_hashes=inp_hashes,
                spatial_info={"held_out_zone": None, "buffer_deg": 0.0, "excluded_cells_count": 0, "remaining_cells_count": 4694},
                sampling_info={"capped": False, "eligible_train_pool_rows": len(train_all), "actual_train_rows": len(train_all), "sampling_method": "full_v5_train", "weight_policy": "w_total = w_sampling * w_regional"},
                reuse_artifact_path=reuse_p,
                force=args.force,
            )
            chrono_manifests.append(m)

    # Stage 3: LOZO Ablation (A1-A3 x 6 folds; A0 already in ablation_lozo_manifests)
    if args.stage in ("all", "ablation_lozo", "summarize"):
        for arm in abl_cfg["arms"][1:]:
            arm_id = arm["arm_id"]
            feats = get_arm_features(arm, base_features)
            for zname in lozo_cfg["zones"].keys():
                fc = fold_cache[zname]
                run_id = f"lozo_{zname}_{arm_id}"
                m = run_single_fit_and_eval(
                    run_id=run_id,
                    experiment_type="lozo_ablation",
                    arm_id=arm_id,
                    held_out_zone=zname,
                    feature_names=feats,
                    train_df=fc["train_df"],
                    val_df=fc["val_df"],
                    cal_df=fc["cal_df"],
                    test_bal_df=fc["test_bal_df"],
                    test_bg_df=fc["test_bg_df"],
                    zone_df=zone_df,
                    zone_lookup=zone_lookup,
                    base_model_cfg=base_model_cfg,
                    eval_cfg=eval_cfg,
                    cfg_hashes=cfg_hashes,
                    inp_hashes=inp_hashes,
                    spatial_info=fc["spatial_info"],
                    sampling_info=fc["sampling_info"],
                    force=args.force,
                )
                ablation_lozo_manifests.append(m)

    if args.stage in ("all", "summarize"):
        summary = aggregate_and_save_results(lozo_manifests, chrono_manifests, ablation_lozo_manifests, eval_cfg, lozo_cfg)
        logger.info(f"Summary complete: {json.dumps(summary)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
