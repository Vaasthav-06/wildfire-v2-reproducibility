"""Build all Research V5 negative-sampling, prevalence-analysis, and evaluation-weight artifacts.

Generates:
- `data/v5/dcns_ratio_distributions.json`
- `data/v5/sampling_v5_train.parquet` (strictly `train` split, ecologically stratified 1:3 DCNS)
- `data/v5/background_eval_v5.parquet` (2024-2025 prevalence-aware daily stratified eval set)
- `data/v5/sample_weights_v5.parquet` (consolidated train + balanced_1to1 val/cal/test + background eval)

Strictly NO predictive model training and NO inspection/tuning on 2024-2025 test labels.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from loguru import logger

from src.v5.contract import (
    DEFAULT_DATASET_V2_PATH,
    DEFAULT_DATASET_V5_CLEAN_PATH,
    GRID_ID,
    KEY_COLS,
    TARGET_COL,
    assign_split,
    validate_key_integrity,
)
from src.v5.sampling_v5 import (
    DEFAULT_BACKGROUND_EVAL_PATH,
    DEFAULT_RATIO_DISTRIBUTIONS_PATH,
    DEFAULT_SAMPLE_WEIGHTS_PATH,
    DEFAULT_SAMPLING_CONFIG_PATH,
    DEFAULT_SAMPLING_TRAIN_PATH,
    ECOLOGICAL_STRATA,
    STRATIFIED_TARGET_SHARES,
    analyze_dcns_ratios,
    audit_existing_dcns,
    build_background_eval_dataset,
    build_det_by_date_lookup,
    build_evi_eligibility_matrix,
    combine_positives_and_controls,
    compute_row_evi_eligibility,
    estimate_domain_prevalence,
    load_all_raw_firms_detection_keys,
    load_eligible_india_cells,
    load_weather_grid,
    sample_dcns_controls,
)


def _check_features_v5_eligibility(df: pd.DataFrame, label: str) -> None:
    """Cross-check M2 `get_eligible_feature_mask()` if M2 caches are already built."""
    cube_path = Path("data/v5/feature_cube_v5.npz")
    static_path = Path("data/v5/cell_static_v5.parquet")
    if not (cube_path.exists() and static_path.exists()):
        logger.info(f"[{label}] M2 feature_cube_v5.npz not yet present; EVI/SRTM/WC checks applied directly.")
        return
    from src.v5.features_v5 import get_eligible_feature_mask

    mask = get_eligible_feature_mask(df[["cell_id", "acq_date"]], cube_path=cube_path, static_path=static_path)
    n_bad = int((~mask).sum())
    if n_bad > 0:
        raise RuntimeError(f"[{label}] {n_bad} rows failed M2 get_eligible_feature_mask()")
    logger.info(f"[{label}] Verified 100.0% ({len(df):,}/{len(df):,}) pass M2 get_eligible_feature_mask().")


def main(config_path: Path | str = DEFAULT_SAMPLING_CONFIG_PATH) -> dict[str, Any]:
    t0 = time.time()
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    excl = int(cfg.get("exclusion_cells", 1))
    target_k = int(cfg.get("final_target_neg_per_pos", 3))
    mode = str(cfg.get("sampling_mode", "stratified_ecological"))
    target_shares = dict(cfg.get("target_strata_shares", STRATIFIED_TARGET_SHARES))
    bg_controls_per_day = int(
        cfg.get("evaluation_regimes", {})
        .get("prevalence_background_test", {})
        .get("controls_per_calendar_day", 500)
    )

    out_train_path = Path(cfg["paths"]["sampling_v5_train"])
    out_bg_path = Path(cfg["paths"]["background_eval_v5"])
    out_weights_path = Path(cfg["paths"]["sample_weights_v5"])
    out_json_path = Path(cfg["paths"]["dcns_ratio_distributions"])
    for p in (out_train_path, out_bg_path, out_weights_path, out_json_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load canonical WeatherGrid & 4,694 mainland-India non-water cells
    logger.info("Loading canonical WeatherGrid and 4,694 mainland-India eligible cells...")
    grid = load_weather_grid()
    n_lat, n_lon = len(grid.lat), len(grid.lon)
    eligible_cells = load_eligible_india_cells()
    cell_to_idx = {cid: i for i, cid in enumerate(eligible_cells["cell_id"])}
    logger.info(f"Eligible mainland-India non-water cells: {len(eligible_cells):,}")

    # 2. Load ALL raw SNPP FIRMS detections (all confidence + all FRP) for strict 3x3 exclusion
    logger.info("Loading ALL raw SNPP FIRMS detections (including low-conf and < 1 MW)...")
    all_det_keys, raw_firms_audit = load_all_raw_firms_detection_keys(grid)
    det_by_date = build_det_by_date_lookup(all_det_keys)
    logger.info(
        f"All raw SNPP exclusion keys: {len(all_det_keys):,} unique (cell_id, acq_date) "
        f"(excluded low-conf={raw_firms_audit['total_low_confidence_rows_excluded_from_controls']:,}, "
        f"<1MW={raw_firms_audit['total_low_frp_rows_excluded_from_controls']:,})"
    )

    # 3. Audit existing v2 / v5_clean DCNS controls
    logger.info("Auditing existing v2 and dataset_v5_clean DCNS controls...")
    dcns_audit = audit_existing_dcns(
        dataset_v2_path=DEFAULT_DATASET_V2_PATH,
        dataset_v5_clean_path=DEFAULT_DATASET_V5_CLEAN_PATH,
        all_detection_keys=all_det_keys,
        grid=grid,
        exclusion_cells=excl,
    )
    logger.info(
        f"DCNS audit: v2 controls={dcns_audit['v2_controls']:,}, "
        f"v5_clean controls={dcns_audit['v5_clean_controls']:,} "
        f"(dropped {dcns_audit['controls_dropped_pct_of_v2']}%), "
        f"3x3 raw-FIRMS collisions={dcns_audit['retained_controls_3x3_raw_firms_collisions']}"
    )

    # 4. Build EVI M-1 / M-2 + Train climatology eligibility matrix
    logger.info("Building M-1 / M-2 EVI and Train-climatology eligibility matrix...")
    month_to_idx, evi_finite, train_clim_finite = build_evi_eligibility_matrix(eligible_cells)

    # 5. Load clean positives from dataset_v5_clean.parquet and apply EVI eligibility
    df_clean_pos = pd.read_parquet(
        DEFAULT_DATASET_V5_CLEAN_PATH,
        columns=["cell_id", "acq_date", "latitude", "longitude", TARGET_COL],
    )
    df_clean_pos = df_clean_pos.loc[df_clean_pos[TARGET_COL] == 1].copy().reset_index(drop=True)
    evi_ok = compute_row_evi_eligibility(
        df_clean_pos, cell_to_idx, month_to_idx, evi_finite, train_clim_finite
    )
    dropped_pos_evi = int((~evi_ok).sum())
    df_clean_pos = df_clean_pos.loc[evi_ok].copy().reset_index(drop=True)
    df_clean_pos["split"] = assign_split(df_clean_pos["acq_date"])
    logger.info(
        f"Eligible positives across all splits: {len(df_clean_pos):,} "
        f"(dropped {dropped_pos_evi} positives failing M-1/M-2/clim EVI)"
    )

    pos_pre_test = df_clean_pos.loc[df_clean_pos["split"].isin(["train", "val", "cal"])].copy()
    pos_train = df_clean_pos.loc[df_clean_pos["split"] == "train"].copy()
    pos_val = df_clean_pos.loc[df_clean_pos["split"] == "val"].copy()
    pos_cal = df_clean_pos.loc[df_clean_pos["split"] == "cal"].copy()
    pos_test = df_clean_pos.loc[df_clean_pos["split"] == "test"].copy()

    # 6. Estimate domain prevalence strictly on train/val/cal (zero test tuning)
    logger.info("Estimating mainland-India daily fire detection prevalence (train/val/cal only)...")
    prevalence_est = estimate_domain_prevalence(
        pos_pre_test, eligible_cells, month_to_idx, evi_finite, train_clim_finite
    )
    logger.info(
        f"Train cell-day prevalence: {prevalence_est['train']['prevalence_all_calendar_days']*100:.4f}% "
        f"(fire days: {prevalence_est['train']['prevalence_fire_days_only']*100:.4f}%)"
    )

    # 7. Analyze 1:1, 1:2, 1:3, 1:5, 1:10 on Train only without fitting any model
    n_features = 38
    if Path("research_v5/configs/features.yaml").exists():
        fcfg = yaml.safe_load(Path("research_v5/configs/features.yaml").read_text(encoding="utf-8"))
        if isinstance(fcfg, dict) and "principal_features" in fcfg:
            n_features = len(fcfg["principal_features"])
    logger.info(f"Analyzing 1:1, 1:2, 1:3, 1:5, 1:10 DCNS ratios on Train (n_features={n_features})...")
    ratio_summaries = analyze_dcns_ratios(
        pos_train_df=pos_train,
        eligible_cells_df=eligible_cells,
        det_by_date=det_by_date,
        month_to_idx=month_to_idx,
        evi_finite=evi_finite,
        train_clim_finite=train_clim_finite,
        n_lat=n_lat,
        n_lon=n_lon,
        ratios=tuple(int(r) for r in cfg.get("candidate_ratios_analyzed", [1, 2, 3, 5, 10])),
        n_features=n_features,
        val_rows=int(2 * len(pos_val)),
        exclusion_cells=excl,
        seed=seed,
    )

    # 8. Build final `sampling_v5_train.parquet` (Train only, stratified 1:3 DCNS)
    logger.info(f"Building final Train dataset ({mode}, 1:{target_k})...")
    neg_train = sample_dcns_controls(
        pos_df=pos_train,
        eligible_cells_df=eligible_cells,
        det_by_date=det_by_date,
        month_to_idx=month_to_idx,
        evi_finite=evi_finite,
        train_clim_finite=train_clim_finite,
        n_lat=n_lat,
        n_lon=n_lon,
        target_ratio=target_k,
        mode=mode,
        target_shares=target_shares,
        exclusion_cells=excl,
        seed=seed,
    )
    train_df = combine_positives_and_controls(pos_train, neg_train, eligible_cells, "train")
    _check_features_v5_eligibility(train_df, "sampling_v5_train")
    train_df.to_parquet(out_train_path, index=False)
    logger.info(f"Saved {out_train_path} ({len(train_df):,} rows)")

    # 9. Build clean India-masked 1:1 balanced benchmarks for val, cal, and test
    balanced_parts: list[pd.DataFrame] = []
    for sp_name, sp_pos, sp_offset in [
        ("val", pos_val, 101),
        ("cal", pos_cal, 202),
        ("test", pos_test, 303),
    ]:
        sp_neg = sample_dcns_controls(
            pos_df=sp_pos,
            eligible_cells_df=eligible_cells,
            det_by_date=det_by_date,
            month_to_idx=month_to_idx,
            evi_finite=evi_finite,
            train_clim_finite=train_clim_finite,
            n_lat=n_lat,
            n_lon=n_lon,
            target_ratio=1,
            mode="uniform",
            exclusion_cells=excl,
            seed=seed + sp_offset,
        )
        sp_df = combine_positives_and_controls(sp_pos, sp_neg, eligible_cells, sp_name)
        _check_features_v5_eligibility(sp_df, f"balanced_1to1_{sp_name}")
        balanced_parts.append(sp_df)
    balanced_1to1_df = pd.concat(balanced_parts, ignore_index=True)

    # 10. Build representative prevalence-aware 2024-2025 `background_eval_v5.parquet`
    logger.info(f"Building prevalence-aware 2024-2025 background_eval_v5.parquet ({bg_controls_per_day}/day)...")
    bg_eval_df = build_background_eval_dataset(
        pos_test_df=pos_test,
        eligible_cells_df=eligible_cells,
        det_by_date=det_by_date,
        month_to_idx=month_to_idx,
        evi_finite=evi_finite,
        train_clim_finite=train_clim_finite,
        n_lat=n_lat,
        n_lon=n_lon,
        start_date="2024-01-01",
        end_date="2025-12-31",
        controls_per_day=bg_controls_per_day,
        exclusion_cells=excl,
        seed=seed,
    )
    _check_features_v5_eligibility(bg_eval_df, "background_eval_v5")
    bg_eval_df.to_parquet(out_bg_path, index=False)
    logger.info(f"Saved {out_bg_path} ({len(bg_eval_df):,} rows)")

    # 11. Build consolidated `sample_weights_v5.parquet`
    logger.info("Building consolidated sample_weights_v5.parquet...")
    w_train = train_df.copy()
    w_train["dataset_regime"] = f"train_{mode}_1to{target_k}"
    w_train["w_eval"] = w_train["population_weight"].astype(np.float32)

    w_bal = balanced_1to1_df.copy()
    w_bal["dataset_regime"] = "balanced_1to1"
    w_bal["w_eval"] = w_bal["population_weight"].astype(np.float32)

    w_bg = bg_eval_df.copy()
    w_bg["w_sampling"] = np.float32(1.0)
    w_bg["class_weight"] = np.float32(1.0)

    common_cols = [
        "cell_id",
        "acq_date",
        "latitude",
        "longitude",
        TARGET_COL,
        "split",
        "dataset_regime",
        "stratum",
        "w_sampling",
        "w_eval",
        "population_weight",
        "inclusion_probability",
        "class_weight",
    ]
    weights_df = pd.concat([w_train[common_cols], w_bal[common_cols], w_bg[common_cols]], ignore_index=True)
    # Verify zero duplicate (cell_id, acq_date) within each dataset_regime
    for reg, grp in weights_df.groupby("dataset_regime"):
        validate_key_integrity(grp, expected_grid_id=GRID_ID, require_target=True)
    weights_df.to_parquet(out_weights_path, index=False)
    logger.info(f"Saved {out_weights_path} ({len(weights_df):,} total rows across 3 regimes)")

    # 12. Save dcns_ratio_distributions.json (no test tuning metrics!)
    strata_cell_counts = eligible_cells["stratum"].value_counts().to_dict()
    bg_summary = {
        "rows": int(len(bg_eval_df)),
        "controls_per_calendar_day": bg_controls_per_day,
        "calendar_days_covered": int(bg_eval_df.loc[bg_eval_df[TARGET_COL] == 0, "acq_date"].nunique()),
        "w_eval_sum_controls": round(float(bg_eval_df.loc[bg_eval_df[TARGET_COL] == 0, "w_eval"].sum()), 1),
    }
    bal_summary = {
        sp: {
            "rows": int(len(sub)),
            "positives": int((sub[TARGET_COL] == 1).sum()),
            "controls": int((sub[TARGET_COL] == 0).sum()),
        }
        for sp, sub in balanced_1to1_df.groupby("split")
    }
    payload = {
        "version": "5.0",
        "grid_id": GRID_ID,
        "eligible_domain": {
            "total_india_non_water_cells": int(len(eligible_cells)),
            "stratum_cell_counts": {s: int(strata_cell_counts.get(s, 0)) for s in ECOLOGICAL_STRATA},
            "dropped_positives_failing_m1_m2_evi": dropped_pos_evi,
        },
        "raw_firms_exclusion_audit": raw_firms_audit,
        "dcns_v2_vs_v5_audit": dcns_audit,
        "domain_prevalence_train_val_cal": prevalence_est,
        "ratio_analysis_train": ratio_summaries,
        "selected_strategy": {
            "strategy": cfg["strategy"],
            "target_ratio": f"1:{target_k}",
            "mode": mode,
            "target_strata_shares": target_shares,
            "train_rows": int(len(train_df)),
            "train_positives": int((train_df[TARGET_COL] == 1).sum()),
            "train_controls": int((train_df[TARGET_COL] == 0).sum()),
            "w_sampling_sum_positives": round(float(train_df.loc[train_df[TARGET_COL] == 1, "w_sampling"].sum()), 2),
            "w_sampling_sum_controls": round(float(train_df.loc[train_df[TARGET_COL] == 0, "w_sampling"].sum()), 2),
        },
        "balanced_1to1_benchmarks": bal_summary,
        "background_eval_v5_summary": bg_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(f"Saved {out_json_path} in {payload['elapsed_seconds']}s")
    gc.collect()
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_SAMPLING_CONFIG_PATH)
    args = parser.parse_args()
    main(args.config)
