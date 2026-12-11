"""Research V5 decoupled post-training calibration, evaluation & statistical validation CLI.

Strict pre-training rules:
- Never fits any predictive model.
- `--dry-run` exercises the full calibration -> val-threshold -> metric -> block-bootstrap ->
  schema validation pipeline using synthetic predictions (`np.random.default_rng(42)`) written
  strictly to a temporary directory without touching `data/v5/` test labels or `research_v5/results/`.
- Real evaluation strictly refuses to run unless an explicit, existing trained V5 model artifact
  is supplied via `--model-path` and `src.v5.model_v5` is available.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from loguru import logger

from src.v5.contract import TARGET_COL, verify_zero_split_overlap
from src.v5.eval_v5 import (
    SCHEMA_FILENAMES,
    apply_calibrator,
    block_bootstrap_auc_ci,
    build_final_metrics_row,
    build_year_month_zone_blocks,
    compute_classification_metrics,
    compute_ece_and_bins,
    compute_monthly_and_seasonal_metrics,
    compute_regional_metrics_table,
    compute_treeshap_summary,
    fit_and_select_calibrator,
    load_evaluation_config,
    run_synthetic_dry_run,
    save_reliability_diagram_plot,
    select_thresholds_on_val,
    validate_dataframe_against_schema,
)


def _score_v2_comparable_cohort(
    eval_cfg: dict[str, Any],
    bal_test_df: pd.DataFrame,
    zone_lookup: dict[str, str],
) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    """Read-only scoring of frozen `v2` production_model.pkl on `v5_clean_1to1_comparable`."""
    v2_cfg = eval_cfg.get("comparable_v2_cohort", {})
    model_path = Path(v2_cfg.get("model_path", "models/v2/production_model.pkl"))
    dataset_v2_path = Path(v2_cfg.get("dataset_v2_path", "data/v2/dataset_v2.parquet"))
    if not model_path.exists() or not dataset_v2_path.exists():
        logger.warning(f"Skipping v2 comparable baseline (missing {model_path} or {dataset_v2_path})")
        return [], []

    from src.features.shared_features import NO_LANDCOVER_9_FEATURE_COLS

    bundle = joblib.load(model_path)
    v2_model = bundle["model"] if isinstance(bundle, dict) else bundle
    v2_cal = bundle.get("calibrator") if isinstance(bundle, dict) else None
    v2_feats = list(bundle.get("features", NO_LANDCOVER_9_FEATURE_COLS)) if isinstance(bundle, dict) else list(NO_LANDCOVER_9_FEATURE_COLS)
    thr_bal = float(bundle.get("threshold", 0.5)) if isinstance(bundle, dict) else 0.5
    thr_hp = float(bundle.get("threshold_high_precision", thr_bal)) if isinstance(bundle, dict) else 0.5
    model_label = f"v2_{bundle.get('model_type', 'ForwardStack')}" if isinstance(bundle, dict) else "v2_production_model"

    v2_cols = ["cell_id", "acq_date", *v2_feats]
    v2_df = pd.read_parquet(dataset_v2_path, columns=v2_cols)
    v2_df["cell_id"] = v2_df["cell_id"].astype(str)
    v2_df["acq_date"] = pd.to_datetime(v2_df["acq_date"]).dt.normalize()

    keys = bal_test_df[["cell_id", "acq_date", TARGET_COL]].copy()
    keys["cell_id"] = keys["cell_id"].astype(str)
    keys["acq_date"] = pd.to_datetime(keys["acq_date"]).dt.normalize()
    joined = keys.merge(v2_df, on=["cell_id", "acq_date"], how="inner")
    del v2_df
    gc.collect()

    if len(joined) == 0:
        logger.warning("Zero overlapping rows between v5 balanced_1to1 test and dataset_v2.parquet")
        return [], []

    X_v2 = joined[v2_feats]
    y_v2 = joined[TARGET_COL].to_numpy(dtype=np.int32)
    probs_raw = np.asarray(v2_model.predict_proba(X_v2), dtype=np.float64)
    if probs_raw.ndim == 2:
        if hasattr(v2_model, "classes_"):
            pos_idx = int(np.flatnonzero(np.asarray(v2_model.classes_) == 1)[0])
            raw_scores = probs_raw[:, pos_idx]
        else:
            raw_scores = probs_raw[:, 1]
    else:
        raw_scores = probs_raw

    if v2_cal is not None:
        cal_scores = np.clip(np.asarray(v2_cal.predict(raw_scores), dtype=np.float64), 0.0, 1.0)
        cal_name = "isotonic"
    else:
        cal_scores = np.clip(raw_scores, 0.0, 1.0)
        cal_name = "raw"

    zones = joined["cell_id"].map(zone_lookup).fillna("Other_Mainland_India").to_numpy()
    blocks = build_year_month_zone_blocks(joined["acq_date"], zones)
    boot_cfg = eval_cfg["bootstrap"]
    ci_res = block_bootstrap_auc_ci(
        y_true=y_v2,
        y_prob=cal_scores,
        block_ids=blocks,
        sample_weight=None,
        n_boot=int(boot_cfg.get("iterations", 500)),
        seed=int(boot_cfg.get("seed", 42)),
        confidence_level=float(boot_cfg.get("confidence_level", 0.95)),
    )

    dataset_version = str(v2_cfg.get("dataset_version", "v5_clean"))
    cohort = str(v2_cfg.get("comparison_cohort", "v5_clean_1to1_comparable"))

    final_rows: list[dict[str, Any]] = []
    for tname, tval in (("thr_balanced", thr_bal), ("thr_high_prec", thr_hp)):
        m = compute_classification_metrics(y_v2, cal_scores, tval, sample_weight=None)
        final_rows.append(
            build_final_metrics_row(
                dataset_version=dataset_version,
                comparison_cohort=cohort,
                dataset_regime="balanced_1to1",
                model_name=model_label,
                calibration_method=cal_name,
                threshold_name=tname,
                threshold_value=tval,
                metrics_dict=m,
                ci_dict=ci_res,
            )
        )

    cal_bins_frames: list[pd.DataFrame] = []
    for strat in eval_cfg["calibration"].get("ece_strategies", ["uniform10", "quantile10"]):
        cal_bins_frames.append(
            compute_ece_and_bins(
                y_true=y_v2,
                y_prob=cal_scores,
                n_bins=int(eval_cfg["calibration"].get("ece_bins", 10)),
                strategy=strat,
                dataset_regime="balanced_1to1",
                calibration_state=cal_name,
            )
        )
    return final_rows, cal_bins_frames


def run_post_training_evaluation(
    config_dir: Path,
    model_path: Path,
    output_dir: Path | None = None,
    include_v2_baseline: bool = False,
) -> dict[str, Any]:
    """Execute decoupled post-training calibration, val thresholding, and holdout evaluation."""
    verify_zero_split_overlap()
    eval_cfg = load_evaluation_config(config_dir / "evaluation.yaml")
    features_cfg = yaml.safe_load((config_dir / "features.yaml").read_text(encoding="utf-8"))

    # Lazy imports for M5 & M2/M4 so `--dry-run` works cleanly before M5 exists
    from src.v5.features_v5 import get_feature_names, materialize_features
    from src.v5.model_v5 import load_model_artifact, predict_raw_scores
    from src.v5.spatial_v5 import load_cell_zone_map

    feature_names = get_feature_names(config_dir / "features.yaml")
    artifact = load_model_artifact(model_path)
    model_name = (
        str(
            artifact.get("model_name")
            or artifact.get("selected_architecture")
            or (artifact.get("metadata") or {}).get("selected_architecture")
            or "v5_model"
        )
        if isinstance(artifact, dict)
        else "v5_model"
    )

    out_dir = Path(output_dir or eval_cfg.get("frozen_outputs_dir", "research_v5/results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    schemas_dir = Path(eval_cfg.get("frozen_outputs_dir", "research_v5/results"))

    zone_df = load_cell_zone_map()
    zone_lookup = dict(zip(zone_df["cell_id"].astype(str), zone_df["zone"].astype(str)))

    sw_path = Path(eval_cfg["regimes"]["balanced_1to1"]["path"])
    bg_path = Path(eval_cfg["regimes"]["prevalence_background"]["path"])

    # 1. Load `cal` & `val` strictly from balanced_1to1 regime
    sw_df = pd.read_parquet(sw_path)
    bal_mask = sw_df["dataset_regime"].astype(str) == "balanced_1to1"
    cal_df = sw_df.loc[bal_mask & (sw_df["split"] == "cal")].reset_index(drop=True)
    val_df = sw_df.loc[bal_mask & (sw_df["split"] == "val")].reset_index(drop=True)
    test_bal_df = sw_df.loc[bal_mask & (sw_df["split"] == "test")].reset_index(drop=True)
    del sw_df
    gc.collect()

    X_cal = materialize_features(cal_df[["cell_id", "acq_date"]], config_path=config_dir / "features.yaml", feature_names=feature_names)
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
    logger.info(f"Selected calibrator strictly on `cal`: {winner} ({cal_res['cal_comparison'][winner]})")

    # 2. Transform `val` raw scores through frozen `cal` winner & select thresholds on calibrated `val`
    X_val = materialize_features(val_df[["cell_id", "acq_date"]], config_path=config_dir / "features.yaml", feature_names=feature_names)
    raw_val = predict_raw_scores(artifact, X_val)
    cal_probs_val = apply_calibrator(cal_res, raw_val)
    y_val = val_df[TARGET_COL].to_numpy(dtype=np.int32)
    thr_cfg = eval_cfg["threshold_selection"]
    thr_res = select_thresholds_on_val(
        y_val=y_val,
        cal_probs_val=cal_probs_val,
        min_precision=float(thr_cfg.get("min_precision", 0.85)),
    )
    logger.info(
        f"Frozen calibrated-val thresholds: thr_balanced={thr_res['thr_balanced']:.6f}, "
        f"thr_high_prec={thr_res['thr_high_prec']:.6f}"
    )

    # 3. Single final holdout evaluation across both regimes (`balanced_1to1`, `prevalence_background`)
    bg_df = pd.read_parquet(bg_path)
    bg_test_df = bg_df.loc[bg_df["split"] == "test"].reset_index(drop=True)
    del bg_df
    gc.collect()

    boot_cfg = eval_cfg["bootstrap"]
    seasons_cfg = eval_cfg.get("seasons")
    final_rows: list[dict[str, Any]] = []
    regional_frames: list[pd.DataFrame] = []
    seasonal_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []

    regime_specs = [
        ("balanced_1to1", "v5_clean_1to1_comparable", test_bal_df, "w_sampling"),
        ("prevalence_background", "v5_prevalence_background", bg_test_df, "w_eval"),
    ]

    for regime_name, cohort_name, df_reg, w_col in regime_specs:
        X_te = materialize_features(df_reg[["cell_id", "acq_date"]], config_path=config_dir / "features.yaml", feature_names=feature_names)
        raw_te = predict_raw_scores(artifact, X_te)
        y_te = df_reg[TARGET_COL].to_numpy(dtype=np.int32)
        w_te = df_reg[w_col].to_numpy(dtype=np.float64) if w_col in df_reg.columns else None

        probs_by_state = {
            "raw": np.clip(raw_te, 0.0, 1.0),
            "isotonic": apply_calibrator(
                {"method": "isotonic", "calibrator": cal_res["fitted_calibrators"]["isotonic"]}, raw_te
            ),
            "platt": apply_calibrator(
                {"method": "platt", "calibrator": cal_res["fitted_calibrators"]["platt"]}, raw_te
            ),
        }
        cal_te = probs_by_state[winner]
        zones_te = df_reg["cell_id"].astype(str).map(zone_lookup).fillna("Other_Mainland_India").to_numpy()
        blocks = build_year_month_zone_blocks(df_reg["acq_date"], zones_te)

        ci_res = block_bootstrap_auc_ci(
            y_true=y_te,
            y_prob=cal_te,
            block_ids=blocks,
            sample_weight=w_te,
            n_boot=int(boot_cfg.get("iterations", 500)),
            seed=int(boot_cfg.get("seed", 42)),
            confidence_level=float(boot_cfg.get("confidence_level", 0.95)),
        )

        for thr_name, thr_val in (
            ("thr_balanced", thr_res["thr_balanced"]),
            ("thr_high_prec", thr_res["thr_high_prec"]),
        ):
            m = compute_classification_metrics(y_te, cal_te, thr_val, sample_weight=w_te)
            final_rows.append(
                build_final_metrics_row(
                    dataset_version="v5_clean",
                    comparison_cohort=cohort_name,
                    dataset_regime=regime_name,
                    model_name=model_name,
                    calibration_method=winner,
                    threshold_name=thr_name,
                    threshold_value=thr_val,
                    metrics_dict=m,
                    ci_dict=ci_res,
                )
            )

        regional_frames.append(
            compute_regional_metrics_table(
                y_true=y_te,
                y_prob=cal_te,
                zones=zones_te,
                threshold=thr_res["thr_balanced"],
                dataset_regime=regime_name,
                sample_weight=w_te,
            )
        )
        seasonal_frames.append(
            compute_monthly_and_seasonal_metrics(
                df_meta=df_reg[["acq_date"]],
                y_true=y_te,
                y_prob=cal_te,
                threshold=thr_res["thr_balanced"],
                dataset_regime=regime_name,
                sample_weight=w_te,
                seasons_cfg=seasons_cfg,
            )
        )
        for state_name, state_probs in probs_by_state.items():
            for strat in cal_cfg.get("ece_strategies", ["uniform10", "quantile10"]):
                calibration_frames.append(
                    compute_ece_and_bins(
                        y_true=y_te,
                        y_prob=state_probs,
                        n_bins=int(cal_cfg.get("ece_bins", 10)),
                        strategy=strat,
                        sample_weight=w_te,
                        dataset_regime=regime_name,
                        calibration_state=state_name,
                    )
                )

        if regime_name == "balanced_1to1" and eval_cfg.get("shap", {}).get("enabled", True):
            shap_cfg = eval_cfg["shap"]
            rng_s = np.random.default_rng(int(shap_cfg.get("seed", 42)))
            bg_n = min(int(shap_cfg.get("background_rows", 1000)), len(X_val))
            ev_n = min(int(shap_cfg.get("eval_rows", 5000)), len(X_te))
            bg_idx = rng_s.choice(len(X_val), size=bg_n, replace=False)
            ev_idx = rng_s.choice(len(X_te), size=ev_n, replace=False)
            raw_tree = artifact.get("model", artifact) if isinstance(artifact, dict) else artifact
            shap_df = compute_treeshap_summary(
                raw_tree,
                X_val.iloc[bg_idx],
                X_te.iloc[ev_idx],
                feature_names=feature_names,
            )
            shap_df.to_csv(out_dir / "shap_importance.csv", index=False)

        del X_te
        gc.collect()

    if include_v2_baseline and eval_cfg.get("comparable_v2_cohort", {}).get("enabled", True):
        v2_rows, _ = _score_v2_comparable_cohort(eval_cfg, test_bal_df, zone_lookup)
        final_rows.extend(v2_rows)

    final_df = pd.DataFrame(final_rows)
    regional_df = pd.concat(regional_frames, ignore_index=True)
    seasonal_df = pd.concat(seasonal_frames, ignore_index=True)
    calibration_df = pd.concat(calibration_frames, ignore_index=True)

    validate_dataframe_against_schema(final_df, schemas_dir / SCHEMA_FILENAMES["final_metrics"])
    validate_dataframe_against_schema(regional_df, schemas_dir / SCHEMA_FILENAMES["regional_metrics"])
    validate_dataframe_against_schema(seasonal_df, schemas_dir / SCHEMA_FILENAMES["seasonal_metrics"])
    validate_dataframe_against_schema(calibration_df, schemas_dir / SCHEMA_FILENAMES["calibration_metrics"])

    final_df.to_csv(out_dir / "final_metrics.csv", index=False)
    regional_df.to_csv(out_dir / "regional_metrics.csv", index=False)
    seasonal_df.to_csv(out_dir / "seasonal_metrics.csv", index=False)
    calibration_df.to_csv(out_dir / "calibration_metrics.csv", index=False)
    save_reliability_diagram_plot(calibration_df, out_dir / "reliability_diagram.png", strategy="uniform10")

    summary = {
        "status": "EVALUATION_COMPLETE",
        "model_path": str(model_path),
        "model_name": model_name,
        "feature_count": int(features_cfg.get("principal_feature_count", len(feature_names))),
        "winner_calibrator": winner,
        "cal_comparison": cal_res["cal_comparison"],
        "thr_balanced": thr_res["thr_balanced"],
        "thr_high_prec": thr_res["thr_high_prec"],
        "outputs_dir": str(out_dir),
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Research V5 decoupled post-training evaluator.")
    parser.add_argument("--config-dir", type=Path, default=Path("research_v5/configs"))
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic pipeline check in a temp directory.")
    parser.add_argument("--include-v2-baseline", action="store_true", help="Include read-only v2 comparable cohort.")
    args = parser.parse_args(argv)

    eval_cfg = load_evaluation_config(args.config_dir / "evaluation.yaml")

    if args.dry_run:
        summary = run_synthetic_dry_run(cfg=eval_cfg, schemas_dir=Path(eval_cfg.get("frozen_outputs_dir", "research_v5/results")))
        print(json.dumps(summary, indent=2))
        return 0

    if args.model_path is None:
        logger.error(
            "Blocked: `--model-path` is required when not using `--dry-run`. "
            "Pre-training evaluation of 2024-2025 `test` data without a trained V5 model is forbidden."
        )
        return 2

    if not args.model_path.exists():
        logger.error(f"Blocked: model artifact does not exist: {args.model_path}")
        return 2

    try:
        import src.v5.model_v5  # noqa: F401
    except ImportError as exc:
        logger.error(f"Blocked: `src.v5.model_v5` is unavailable ({exc}). Complete M5 training first.")
        return 2

    summary = run_post_training_evaluation(
        config_dir=args.config_dir,
        model_path=args.model_path,
        output_dir=args.output_dir,
        include_v2_baseline=args.include_v2_baseline,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
