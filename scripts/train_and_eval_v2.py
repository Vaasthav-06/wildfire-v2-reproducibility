"""One-command v2 training, chronological evaluation, ablations, LOZO, and paper export.

Why this replaces legacy scripts/train_models.py:
- Strict chronological split (Train -> Validation -> Calibration -> Untouched Test).
- Principal model selected on Validation ROC-AUC, never on Test.
- Calibration (IsotonicRegression) and operating thresholds fitted on Calibration only.
- Uses GPU for XGBoost, LightGBM, and CatBoost when available.
- Produces every table and vector PDF / 300-dpi PNG figure needed for the review.
"""
from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import argparse
import gc
import json
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
import lightgbm
import catboost
from loguru import logger

from src.config_v2 import ensure_output_dirs, load_config
from src.feature_contract import CONTRACT_VERSION, FEATURE_COLS, TARGET_COL, WEIGHT_COL
from src.features.shared_features import (
    NO_LANDCOVER_9_FEATURE_COLS,
    WEB_14_FEATURE_COLS,
    build_web14_features,
    compute_vpd_kpa,
)
from src.models.evaluation_v2 import block_bootstrap, paired_auc_bootstrap
from src.models.forward_stack import ForwardStack
from src.models.plots_v2 import (
    plot_ablation_results,
    plot_calibration_single_protocol,
    plot_lozo_comparison,
    plot_model_comparison_bars,
    plot_monthly_diagnostics,
    plot_roc_pr_and_confusion,
    plot_sampling_comparison,
    plot_shap_and_meta,
)
from src.models.trainer_v2 import (
    build_base_candidates,
    build_xgb,
    compute_calibration_bins,
    compute_classification_metrics,
    detect_gpu_backends,
    fit_isotonic_and_thresholds,
    positive_proba,
)


def _to_latex_booktabs(df: pd.DataFrame, caption: str, label: str, out_path: Path) -> None:
    tex = df.to_latex(index=False, float_format=lambda x: f"{x:.4f}", escape=True)
    wrapped = (
        "\\begin{table}[!tb]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
        "\\resizebox{\\columnwidth}{!}{%\n"
        f"{tex}"
        "}\n\\end{table}\n"
    )
    out_path.write_text(wrapped, encoding="utf-8")


def _fit_and_calibrate_variant(
    name: str,
    estimator: Any,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    min_prec: float,
    dates_tr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit one model on Train, score Val, calibrate & threshold on Cal, score Test once."""
    t0 = time.time()
    if isinstance(estimator, ForwardStack):
        assert dates_tr is not None
        estimator.fit(X_tr, y_tr, dates_tr)
    else:
        estimator.fit(X_tr, y_tr)
    fit_s = round(time.time() - t0, 2)

    val_raw = positive_proba(estimator, X_val)
    val_auc = float(compute_classification_metrics(y_val, val_raw, 0.5)["roc_auc"])

    cal_raw = positive_proba(estimator, X_cal)
    calibrator, thr_bal, thr_hp = fit_isotonic_and_thresholds(cal_raw, y_cal, min_precision=min_prec)

    test_raw = positive_proba(estimator, X_te)
    test_cal = calibrator.predict(test_raw)

    raw_m = compute_classification_metrics(y_te, test_raw, 0.5)
    cal_bal_m = compute_classification_metrics(y_te, test_cal, thr_bal)
    cal_hp_m = compute_classification_metrics(y_te, test_cal, thr_hp)

    logger.info(
        f"{name:22s} | fit={fit_s:6.1f}s | val_auc={val_auc:.4f} | "
        f"test_auc={cal_bal_m['roc_auc']:.4f} | test_ap={cal_bal_m['pr_auc_ap']:.4f} | "
        f"f1(bal)={cal_bal_m['f1']:.4f} | brier={cal_bal_m['brier']:.4f}"
    )
    return {
        "name": name,
        "estimator": estimator,
        "calibrator": calibrator,
        "fit_seconds": fit_s,
        "val_roc_auc": val_auc,
        "thr_balanced": thr_bal,
        "thr_high_prec": thr_hp,
        "test_raw_probs": test_raw,
        "test_cal_probs": test_cal,
        "test_raw_metrics": raw_m,
        "test_cal_balanced": cal_bal_m,
        "test_cal_high_prec": cal_hp_m,
    }


def run_sampling_comparison(
    cfg: dict[str, Any],
    df_all: pd.DataFrame,
    ru_neg: pd.DataFrame,
    df_test: pd.DataFrame,
    gpu_xgb: bool,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    """Compare DCNS vs Random-Uniform controls on identical 2018-2023 positives and 2024-2025 holdout (R08)."""
    logger.info("Running R08 controlled sampling comparison (DCNS vs Random-Uniform)...")
    pre_test = df_all.loc[df_all["acq_date"] <= pd.Timestamp(cfg["splits"]["cal_end"])]
    pos_pre = pre_test.loc[pre_test[TARGET_COL] == 1]

    X_dc = pre_test[NO_LANDCOVER_9_FEATURE_COLS]
    y_dc = pre_test[TARGET_COL].to_numpy(dtype=np.int32)

    df_ru = pd.concat(
        [pos_pre[[*NO_LANDCOVER_9_FEATURE_COLS, TARGET_COL]], ru_neg[[*NO_LANDCOVER_9_FEATURE_COLS, TARGET_COL]]],
        ignore_index=True,
    )
    X_ru = df_ru[NO_LANDCOVER_9_FEATURE_COLS]
    y_ru = df_ru[TARGET_COL].to_numpy(dtype=np.int32)

    X_te = df_test[NO_LANDCOVER_9_FEATURE_COLS]
    y_te = df_test[TARGET_COL].to_numpy(dtype=np.int32)

    xgb_dc = build_xgb(cfg, gpu_xgb).fit(X_dc, y_dc)
    xgb_ru = build_xgb(cfg, gpu_xgb).fit(X_ru, y_ru)

    p_dc = positive_proba(xgb_dc, X_te)
    p_ru = positive_proba(xgb_ru, X_te)

    rows = [
        {"strategy": "DCNS (1:1 date-matched)", **compute_classification_metrics(y_te, p_dc, 0.5)},
        {"strategy": "Random-Uniform (RU)", **compute_classification_metrics(y_te, p_ru, 0.5)},
    ]
    pd.DataFrame(rows).to_csv(tables_dir / "sampling_comparison_overall.csv", index=False)

    # Monthly recall + seasonal correlation check
    test_months = pd.to_datetime(df_test["acq_date"]).dt.to_period("M").astype(str)
    m_rows = []
    for month, idx in df_test.groupby(test_months).groups.items():
        pos = np.asarray(list(idx))
        yt = y_te[pos]
        dc_m = compute_classification_metrics(yt, p_dc[pos], 0.5)
        ru_m = compute_classification_metrics(yt, p_ru[pos], 0.5)
        m_rows.append(
            {
                "month": month,
                "n_rows": len(pos),
                "dcns_recall": dc_m["recall"],
                "ru_recall": ru_m["recall"],
                "dcns_fpr": dc_m["fpr"],
                "ru_fpr": ru_m["fpr"],
                "dcns_auc": dc_m["roc_auc"],
                "ru_auc": ru_m["roc_auc"],
            }
        )
    mdf = pd.DataFrame(m_rows).sort_values("month").reset_index(drop=True)
    mdf.to_csv(tables_dir / "sampling_comparison_monthly.csv", index=False)
    plot_sampling_comparison(mdf, figures_dir)


def run_ablations(
    cfg: dict[str, Any],
    xgb_full: Any,
    full_test_auc: float,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    gpu_xgb: bool,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    """Run coupled group perturbations AND retrained feature-group removals (R08, R05)."""
    logger.info("Running R08 coupled perturbation + retrained removal ablations...")
    groups = {
        "Meteorology (T, RH, Wind, VPD, VPDxWind)": ["temp", "humidity", "wind", "vpd", "vpd_wind"],
        "Vegetation (MODIS EVI)": ["evi"],
        "Topography (SRTM Elevation)": ["elevation_m"],
        "Calendar (Month sin/cos)": ["month_sin", "month_cos"],
    }

    tr_means = X_tr.mean(axis=0)
    ab_rows = []

    for gname, cols in groups.items():
        # (a) Coupled perturbation on test set (no inconsistent weather vectors)
        Xp = X_te.copy()
        if "Meteorology" in gname:
            t_mean = np.full(len(Xp), tr_means["temp"], dtype=np.float32)
            h_mean = np.full(len(Xp), tr_means["humidity"], dtype=np.float32)
            w_mean = np.full(len(Xp), tr_means["wind"], dtype=np.float32)
            vpd_recomp = compute_vpd_kpa(t_mean, h_mean)
            Xp["temp"] = t_mean
            Xp["humidity"] = h_mean
            Xp["wind"] = w_mean
            Xp["vpd"] = vpd_recomp
            Xp["vpd_wind"] = np.round(vpd_recomp * w_mean, 4).astype(np.float32)
        else:
            for c in cols:
                Xp[c] = np.float32(tr_means[c])

        p_pert = positive_proba(xgb_full, Xp)
        pert_auc = float(compute_classification_metrics(y_te, p_pert, 0.5)["roc_auc"])

        # (b) Retrained removal model (XGBoost refit without this group)
        keep_cols = [c for c in NO_LANDCOVER_9_FEATURE_COLS if c not in cols]
        m_rem = build_xgb(cfg, gpu_xgb).fit(X_tr[keep_cols], y_tr)
        p_rem = positive_proba(m_rem, X_te[keep_cols])
        rem_auc = float(compute_classification_metrics(y_te, p_rem, 0.5)["roc_auc"])

        ab_rows.append(
            {
                "group": gname,
                "perturbation_auc": pert_auc,
                "perturbation_delta_auc": pert_auc - full_test_auc,
                "retrained_auc": rem_auc,
                "retrained_delta_auc": rem_auc - full_test_auc,
            }
        )

    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(tables_dir / "ablation_results.csv", index=False)
    _to_latex_booktabs(
        ab_df,
        "Feature-group sensitivity: coupled perturbation vs. retrained removal (XGBoost, 2024--2025 holdout).",
        "tab:ablation_v2",
        tables_dir / "table_ablation.tex",
    )
    plot_ablation_results(ab_df, figures_dir)


def run_lozo_spatial_cv(
    cfg: dict[str, Any],
    df_all: pd.DataFrame,
    gpu_xgb: bool,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    """Run matched-budget Leave-One-Zone-Out (LOZO) evaluation with 0.5-deg buffer (R10)."""
    logger.info("Running R10 matched-budget LOZO spatial cross-validation...")
    seed = int(cfg["project"]["random_seed"])
    rng = np.random.default_rng(seed)
    max_rows = int(cfg["lozo"]["max_train_rows_per_fold"])
    buffer_deg = 0.5

    pre_test = df_all.loc[df_all["acq_date"] <= pd.Timestamp(cfg["splits"]["cal_end"])].reset_index(drop=True)
    test_df = df_all.loc[df_all["acq_date"] >= pd.Timestamp(cfg["splits"]["test_start"])].reset_index(drop=True)

    # Matched-budget temporal baseline (500k rows from 2018-2023 across India)
    if len(pre_test) > max_rows:
        idx_temp = rng.choice(len(pre_test), size=max_rows, replace=False)
        temp_sub = pre_test.iloc[idx_temp]
    else:
        temp_sub = pre_test
    xgb_temp = build_xgb(cfg, gpu_xgb).fit(temp_sub[NO_LANDCOVER_9_FEATURE_COLS], temp_sub[TARGET_COL].to_numpy(dtype=np.int32))

    lozo_rows = []
    for zname, b in cfg["lozo"]["zones"].items():
        in_zone_test = (
            test_df["latitude"].between(b["lat_min"], b["lat_max"])
            & test_df["longitude"].between(b["lon_min"], b["lon_max"])
        )
        z_test = test_df.loc[in_zone_test]
        if z_test.empty or z_test[TARGET_COL].nunique() < 2:
            continue

        in_buf_pre = (
            pre_test["latitude"].between(b["lat_min"] - buffer_deg, b["lat_max"] + buffer_deg)
            & pre_test["longitude"].between(b["lon_min"] - buffer_deg, b["lon_max"] + buffer_deg)
        )
        outside_pre = pre_test.loc[~in_buf_pre]
        if len(outside_pre) > max_rows:
            idx_o = rng.choice(len(outside_pre), size=max_rows, replace=False)
            z_train = outside_pre.iloc[idx_o]
        else:
            z_train = outside_pre

        xgb_z = build_xgb(cfg, gpu_xgb).fit(z_train[NO_LANDCOVER_9_FEATURE_COLS], z_train[TARGET_COL].to_numpy(dtype=np.int32))
        y_zt = z_test[TARGET_COL].to_numpy(dtype=np.int32)
        p_lozo = positive_proba(xgb_z, z_test[NO_LANDCOVER_9_FEATURE_COLS])
        p_temp = positive_proba(xgb_temp, z_test[NO_LANDCOVER_9_FEATURE_COLS])

        m_lozo = compute_classification_metrics(y_zt, p_lozo, 0.5)
        m_temp = compute_classification_metrics(y_zt, p_temp, 0.5)

        lozo_rows.append(
            {
                "zone": zname,
                "lat_range": f"{b['lat_min']}-{b['lat_max']}",
                "lon_range": f"{b['lon_min']}-{b['lon_max']}",
                "train_rows": int(len(z_train)),
                "buffer_excluded_rows": int(in_buf_pre.sum()),
                "test_pos": m_lozo["positives"],
                "test_neg": m_lozo["controls"],
                "temporal_baseline_auc": m_temp["roc_auc"],
                "lozo_roc_auc": m_lozo["roc_auc"],
                "lozo_pr_auc_ap": m_lozo["pr_auc_ap"],
                "lozo_precision": m_lozo["precision"],
                "lozo_recall": m_lozo["recall"],
                "lozo_fpr": m_lozo["fpr"],
                "lozo_f1": m_lozo["f1"],
            }
        )

    lozo_df = pd.DataFrame(lozo_rows)
    lozo_df.to_csv(tables_dir / "lozo_results.csv", index=False)
    _to_latex_booktabs(
        lozo_df[["zone", "test_pos", "test_neg", "temporal_baseline_auc", "lozo_roc_auc", "lozo_precision", "lozo_recall", "lozo_fpr"]],
        "Matched-budget (500k training rows) Leave-One-Zone-Out spatial generalization across India.",
        "tab:lozo_v2",
        tables_dir / "table_lozo.tex",
    )
    plot_lozo_comparison(lozo_df, figures_dir)


def run_shap_analysis(
    cfg: dict[str, Any],
    stack_model: ForwardStack,
    xgb_model: Any,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    """Compute clearly labeled meta-learner coefficients, meta SHAP, and XGBoost SHAP (R12)."""
    logger.info("Running R12 SHAP attribution and meta-learner weight analysis...")
    seed = int(cfg["project"]["random_seed"])
    n_bg = int(cfg["training"]["shap_background_rows"])
    n_eval = int(cfg["training"]["shap_eval_rows"])

    X_bg = X_tr.sample(min(n_bg, len(X_tr)), random_state=seed)
    X_ev = X_te.sample(min(n_eval, len(X_te)), random_state=seed)

    # Meta-learner signed coefficients vs LinearExplainer SHAP on base probabilities
    meta_names = stack_model.estimator_names_
    coefs = stack_model.final_estimator_.coef_.ravel()
    meta_coef_df = pd.DataFrame({"base_model": meta_names, "coefficient": coefs})
    meta_coef_df.to_csv(tables_dir / "meta_learner_coefficients.csv", index=False)

    meta_bg = np.column_stack([positive_proba(m, X_bg) for m in stack_model.estimators_])
    meta_ev = np.column_stack([positive_proba(m, X_ev) for m in stack_model.estimators_])
    meta_exp = shap.LinearExplainer(stack_model.final_estimator_, meta_bg)
    meta_sv = np.asarray(meta_exp.shap_values(meta_ev))
    meta_shap_df = pd.DataFrame(
        {"base_model": meta_names, "mean_abs_shap": np.abs(meta_sv).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    meta_shap_df.to_csv(tables_dir / "meta_learner_shap.csv", index=False)

    # Feature-level TreeSHAP via XGBoost native pred_contribs (avoids shap 0.49 / xgb 3.x base_score bug)
    xgb_cpu = xgb_model
    try:
        xgb_cpu.set_params(device="cpu")
    except Exception:
        pass
    contribs = xgb_cpu.get_booster().predict(xgboost.DMatrix(X_ev), pred_contribs=True)
    feat_sv = np.asarray(contribs[:, :-1], dtype=np.float64)
    feat_shap_df = pd.DataFrame(
        {"feature": NO_LANDCOVER_9_FEATURE_COLS, "mean_abs_shap": np.abs(feat_sv).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    feat_shap_df.to_csv(tables_dir / "feature_shap_importance.csv", index=False)

    vpd_idx = NO_LANDCOVER_9_FEATURE_COLS.index("vpd")
    plot_shap_and_meta(
        meta_coef_df=meta_coef_df,
        meta_shap_df=meta_shap_df,
        feat_shap_df=feat_shap_df,
        vpd_vals=X_ev["vpd"].to_numpy(),
        vpd_shap=feat_sv[:, vpd_idx],
        evi_vals=X_ev["evi"].to_numpy(),
        out_dir=figures_dir,
    )


def main(config_path: Path | None = None, shap_only: bool = False) -> None:
    t0 = time.time()
    cfg = load_config(config_path)
    ensure_output_dirs(cfg)

    seed = int(cfg["project"]["random_seed"])
    data_v2_dir: Path = cfg["paths"]["data_v2_dir"]
    models_v2_dir: Path = cfg["paths"]["models_v2_dir"]
    results_v2_dir: Path = cfg["paths"]["results_v2_dir"]
    tables_dir = results_v2_dir / "tables"
    figures_dir = results_v2_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.add(cfg["paths"]["logs_dir"] / "train_and_eval_v2.log", rotation="20 MB", level="INFO")
    gpu_map = detect_gpu_backends() if cfg["project"]["use_gpu"] else {"xgboost": False, "lightgbm": False, "catboost": False}
    logger.info(f"GPU availability: {gpu_map}")

    # 1. Load unified dataset and partition chronologically
    df_all = pd.read_parquet(data_v2_dir / "dataset_v2.parquet")
    df_all["acq_date"] = pd.to_datetime(df_all["acq_date"])
    df_all = df_all.sort_values(["acq_date", "cell_id"], kind="stable").reset_index(drop=True)

    sp = cfg["splits"]
    train_df = df_all.loc[df_all["acq_date"].between(pd.Timestamp(sp["train_start"]), pd.Timestamp(sp["train_end"]))].reset_index(drop=True)
    val_df = df_all.loc[df_all["acq_date"].between(pd.Timestamp(sp["val_start"]), pd.Timestamp(sp["val_end"]))].reset_index(drop=True)
    cal_df = df_all.loc[df_all["acq_date"].between(pd.Timestamp(sp["cal_start"]), pd.Timestamp(sp["cal_end"]))].reset_index(drop=True)
    test_df = df_all.loc[df_all["acq_date"].between(pd.Timestamp(sp["test_start"]), pd.Timestamp(sp["test_end"]))].reset_index(drop=True)

    X_tr, y_tr = train_df[NO_LANDCOVER_9_FEATURE_COLS], train_df[TARGET_COL].to_numpy(dtype=np.int32)
    X_val, y_val = val_df[NO_LANDCOVER_9_FEATURE_COLS], val_df[TARGET_COL].to_numpy(dtype=np.int32)
    X_cal, y_cal = cal_df[NO_LANDCOVER_9_FEATURE_COLS], cal_df[TARGET_COL].to_numpy(dtype=np.int32)
    X_te, y_te = test_df[NO_LANDCOVER_9_FEATURE_COLS], test_df[TARGET_COL].to_numpy(dtype=np.int32)

    if shap_only:
        bundle = joblib.load(models_v2_dir / "production_model.pkl")
        stack_model = joblib.load(models_v2_dir / "forward_stack_v2.pkl")
        xgb_model = joblib.load(models_v2_dir / "xgboost_v2.pkl")
        run_shap_analysis(cfg, stack_model, xgb_model, X_tr, X_te, tables_dir, figures_dir)
        run_manifest = {
            "principal_model": bundle["model_type"],
            "principal_val_roc_auc": bundle["val_roc_auc"],
            "principal_test_metrics": bundle["test_metrics"],
            "ece_raw_uniform10": bundle["ece_raw_uniform10"],
            "ece_cal_uniform10": bundle["ece_cal_uniform10"],
            "gpu_used": gpu_map,
            "software_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "sklearn": sklearn.__version__,
                "xgboost": xgboost.__version__,
                "lightgbm": lightgbm.__version__,
                "catboost": catboost.__version__,
                "shap": shap.__version__,
            },
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        (results_v2_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
        logger.info(f"SHAP + manifest finalized in {run_manifest['elapsed_seconds']}s!")
        return

    min_prec = float(cfg["training"]["target_precision_min"])

    # 2. Fit all 5 base learners + ForwardStack (R07)
    base_candidates = build_base_candidates(cfg, gpu_map)
    stack_est = ForwardStack(
        list(build_base_candidates(cfg, gpu_map).items()),
        seed=seed,
        n_splits=int(cfg["training"]["forward_stack_splits"]),
    )

    results_by_model: dict[str, dict[str, Any]] = {}
    for mname, est in base_candidates.items():
        results_by_model[mname] = _fit_and_calibrate_variant(
            mname, est, X_tr, y_tr, X_val, y_val, X_cal, y_cal, X_te, y_te, min_prec
        )

    results_by_model["Forward Stack"] = _fit_and_calibrate_variant(
        "Forward Stack",
        stack_est,
        X_tr,
        y_tr,
        X_val,
        y_val,
        X_cal,
        y_cal,
        X_te,
        y_te,
        min_prec,
        dates_tr=train_df["acq_date"].to_numpy(dtype="datetime64[D]"),
    )

    # 3. Also evaluate Web-14 (N01) and No-LandCover-9 (R05) baselines
    X_tr_14 = build_web14_features(train_df)
    X_val_14 = build_web14_features(val_df)
    X_cal_14 = build_web14_features(cal_df)
    X_te_14 = build_web14_features(test_df)
    results_by_model["XGBoost (Web-14 Baseline)"] = _fit_and_calibrate_variant(
        "XGBoost (Web-14 Baseline)",
        build_xgb(cfg, gpu_map["xgboost"]),
        X_tr_14, y_tr, X_val_14, y_val, X_cal_14, y_cal, X_te_14, y_te, min_prec,
    )

    results_by_model["XGBoost (WorldCover-20, 100% India)"] = _fit_and_calibrate_variant(
        "XGBoost (WorldCover-20, 100% India)",
        build_xgb(cfg, gpu_map["xgboost"]),
        train_df[FEATURE_COLS], y_tr,
        val_df[FEATURE_COLS], y_val,
        cal_df[FEATURE_COLS], y_cal,
        test_df[FEATURE_COLS], y_te,
        min_prec,
    )

    # Strictly post-2021 temporally consistent WorldCover sensitivity (2022 train -> 2023 val/cal -> 2024-2025 test)
    post21_tr = train_df.loc[train_df["acq_date"] >= pd.Timestamp("2022-01-01")].reset_index(drop=True)
    p21_y_tr = post21_tr[TARGET_COL].to_numpy(dtype=np.int32)
    p21_no_lc = _fit_and_calibrate_variant(
        "XGBoost (9 feat, 2022+ Train)",
        build_xgb(cfg, gpu_map["xgboost"]),
        post21_tr[NO_LANDCOVER_9_FEATURE_COLS], p21_y_tr,
        X_val, y_val, X_cal, y_cal, X_te, y_te, min_prec,
    )
    p21_wc = _fit_and_calibrate_variant(
        "XGBoost (20 feat, 100% WC 2021, 2022+ Train)",
        build_xgb(cfg, gpu_map["xgboost"]),
        post21_tr[FEATURE_COLS], p21_y_tr,
        val_df[FEATURE_COLS], y_val, cal_df[FEATURE_COLS], y_cal, test_df[FEATURE_COLS], y_te, min_prec,
    )
    pd.DataFrame(
        [
            {"variant": "Full 2018-2022 Train (9 feat, No-LC)", "val_roc_auc": results_by_model["XGBoost"]["val_roc_auc"], **results_by_model["XGBoost"]["test_cal_balanced"]},
            {"variant": "Full 2018-2022 Train (20 feat, 100% WC 2021)", "val_roc_auc": results_by_model["XGBoost (WorldCover-20, 100% India)"]["val_roc_auc"], **results_by_model["XGBoost (WorldCover-20, 100% India)"]["test_cal_balanced"]},
            {"variant": p21_no_lc["name"], "val_roc_auc": p21_no_lc["val_roc_auc"], **p21_no_lc["test_cal_balanced"]},
            {"variant": p21_wc["name"], "val_roc_auc": p21_wc["val_roc_auc"], **p21_wc["test_cal_balanced"]},
        ]
    ).to_csv(tables_dir / "worldcover_100pct_sensitivity.csv", index=False)

    # 4. Select principal 20-feature model strictly on Validation ROC-AUC (R09)
    main_20_names = [*base_candidates.keys(), "Forward Stack"]
    principal_name = max(main_20_names, key=lambda n: results_by_model[n]["val_roc_auc"])
    principal_res = results_by_model[principal_name]
    logger.info(f"Principal 20-feature model selected on Validation ROC-AUC: {principal_name} ({principal_res['val_roc_auc']:.4f})")

    # Build summary comparison table
    summary_rows = []
    for mname, res in results_by_model.items():
        summary_rows.append(
            {
                "model": mname,
                "val_roc_auc": res["val_roc_auc"],
                "fit_seconds": res["fit_seconds"],
                "thr_balanced": res["thr_balanced"],
                "thr_high_prec": res["thr_high_prec"],
                **res["test_cal_balanced"],
                "precision_at_hp_thr": res["test_cal_high_prec"]["precision"],
                "recall_at_hp_thr": res["test_cal_high_prec"]["recall"],
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(tables_dir / "model_comparison_2024_2025.csv", index=False)
    _to_latex_booktabs(
        summary_df[["model", "val_roc_auc", "roc_auc", "pr_auc_ap", "brier", "precision", "recall", "f1"]],
        "Chronological 2024--2025 holdout comparison (models selected on 2023 validation, calibrated on 2023 Q4).",
        "tab:model_comparison_v2",
        tables_dir / "table_model_comparison.tex",
    )

    # 5. Block bootstrap CIs + paired AUC comparison on untouched Test (R09)
    logger.info("Computing monthly block bootstrap CIs and paired AUC comparisons...")
    test_blocks = test_df["acq_date"].dt.to_period("M").astype(str).to_numpy()
    n_boot = int(cfg["training"]["bootstrap_iterations"])
    p_ci = block_bootstrap(
        y_te, principal_res["test_cal_probs"], principal_res["thr_balanced"], test_blocks,
        iterations=n_boot, seed=seed,
    )
    w_ci = block_bootstrap(
        y_te, principal_res["test_cal_probs"], principal_res["thr_balanced"], test_blocks,
        weights=test_df[WEIGHT_COL].to_numpy(dtype=np.float64), iterations=n_boot, seed=seed,
    )
    paired_cmp = {}
    for other in main_20_names:
        if other != principal_name:
            paired_cmp[other] = paired_auc_bootstrap(
                y_te, principal_res["test_cal_probs"], results_by_model[other]["test_cal_probs"],
                test_blocks, iterations=n_boot, seed=seed,
            )
    (results_v2_dir / "uncertainty_and_paired_tests.json").write_text(
        json.dumps(
            {
                "principal_model": principal_name,
                "sampled_block_bootstrap_95ci": p_ci,
                "eligible_weighted_block_bootstrap_95ci": w_ci,
                "paired_auc_vs_principal": paired_cmp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 6. Single-protocol calibration bins & monthly diagnostics (R11)
    bins_raw, ece_raw = compute_calibration_bins(y_te, principal_res["test_raw_probs"], n_bins=10, strategy="uniform")
    bins_cal, ece_cal = compute_calibration_bins(y_te, principal_res["test_cal_probs"], n_bins=10, strategy="uniform")
    bins_q10, ece_q10 = compute_calibration_bins(y_te, principal_res["test_cal_probs"], n_bins=10, strategy="quantile")
    bins_cal.to_csv(tables_dir / "calibration_bins_uniform10.csv", index=False)
    bins_q10.to_csv(tables_dir / "calibration_bins_quantile10.csv", index=False)

    all_models_bins = {}
    for mname in main_20_names:
        bdf, mece = compute_calibration_bins(y_te, results_by_model[mname]["test_cal_probs"], n_bins=10, strategy="uniform")
        all_models_bins[mname] = (bdf, mece)

    monthly_rows = []
    for m_str, idxs in test_df.groupby(test_df["acq_date"].dt.to_period("M").astype(str)).groups.items():
        pos = np.asarray(list(idxs))
        mm = compute_classification_metrics(y_te[pos], principal_res["test_cal_probs"][pos], principal_res["thr_balanced"])
        monthly_rows.append({"month": m_str, **mm})
    monthly_df = pd.DataFrame(monthly_rows).sort_values("month").reset_index(drop=True)
    monthly_df.to_csv(tables_dir / "monthly_test_metrics.csv", index=False)

    # 7. Reserve-level evaluation on 2024-2025 overlapping cells (Kukrail, Corbett, Jyotikuchi, Laisong, Similipal)
    res_map = pd.read_parquet(data_v2_dir / "reserve_era5_cells.parquet")
    res_rows = []
    for rid, rgrp in res_map.groupby("reserve_id"):
        cell_set = set(rgrp["cell_id"])
        mask = test_df["cell_id"].isin(cell_set).to_numpy()
        if not mask.any() or len(np.unique(y_te[mask])) < 2:
            res_rows.append(
                {
                    "reserve_id": rid,
                    "n_rows": int(mask.sum()),
                    "positives": int((y_te[mask] == 1).sum()) if mask.any() else 0,
                    "controls": int((y_te[mask] == 0).sum()) if mask.any() else 0,
                    "status": "insufficient_both_classes_in_test",
                }
            )
        else:
            rm = compute_classification_metrics(y_te[mask], principal_res["test_cal_probs"][mask], principal_res["thr_balanced"])
            res_rows.append({"reserve_id": rid, "status": "evaluated", **rm})
    pd.DataFrame(res_rows).to_csv(tables_dir / "reserve_stage1_test_metrics.csv", index=False)

    # 8. Plot main benchmark, ROC/PR/CM, calibration, and monthly figures
    plot_model_comparison_bars(summary_df, figures_dir)
    plot_roc_pr_and_confusion(
        y_te,
        {m: results_by_model[m]["test_cal_probs"] for m in main_20_names},
        principal_res["test_cal_balanced"],
        principal_name,
        principal_res["thr_balanced"],
        figures_dir,
    )
    plot_calibration_single_protocol(
        bins_raw, bins_cal, ece_raw, ece_cal, all_models_bins, principal_name, figures_dir
    )
    plot_monthly_diagnostics(monthly_df, principal_name, figures_dir)

    # 9. Save production bundle to models/v2/production_model.pkl
    bundle = {
        "model": principal_res["estimator"],
        "calibrator": principal_res["calibrator"],
        "threshold": principal_res["thr_balanced"],
        "threshold_high_precision": principal_res["thr_high_prec"],
        "features": NO_LANDCOVER_9_FEATURE_COLS,
        "contract_version": CONTRACT_VERSION,
        "model_type": principal_name,
        "best_single": principal_name,
        "xgb_explainer_model": results_by_model["XGBoost"]["estimator"],
        "seed": seed,
        "val_roc_auc": principal_res["val_roc_auc"],
        "test_metrics": principal_res["test_cal_balanced"],
        "ece_raw_uniform10": ece_raw,
        "ece_cal_uniform10": ece_cal,
        "preprocessing": "Shared src/features/shared_features.py (9-feature strictly causal set: Magnus RH, Tetens VPD, M-1 EVI, SRTM elevation, calendar harmonics)",
    }
    joblib.dump(bundle, models_v2_dir / "production_model.pkl")
    joblib.dump(results_by_model["XGBoost"]["estimator"], models_v2_dir / "xgboost_v2.pkl")
    joblib.dump(results_by_model["Forward Stack"]["estimator"], models_v2_dir / "forward_stack_v2.pkl")

    # Save fit-stage lineage table (R07)
    stack_obj: ForwardStack = results_by_model["Forward Stack"]["estimator"]
    (results_v2_dir / "forward_folds.json").write_text(json.dumps(stack_obj.fold_boundaries_, indent=2), encoding="utf-8")
    fit_lineage = [
        {"stage": "Train (Base learners + ForwardStack OOF)", "start": sp["train_start"], "end": sp["train_end"], "rows": len(train_df), "positives": int((y_tr == 1).sum()), "controls": int((y_tr == 0).sum()), "seed": seed},
        {"stage": "Validation (Principal model selection)", "start": sp["val_start"], "end": sp["val_end"], "rows": len(val_df), "positives": int((y_val == 1).sum()), "controls": int((y_val == 0).sum()), "seed": seed},
        {"stage": "Calibration (Isotonic + thresholds)", "start": sp["cal_start"], "end": sp["cal_end"], "rows": len(cal_df), "positives": int((y_cal == 1).sum()), "controls": int((y_cal == 0).sum()), "seed": seed},
        {"stage": "Untouched Test (Single final scoring)", "start": sp["test_start"], "end": sp["test_end"], "rows": len(test_df), "positives": int((y_te == 1).sum()), "controls": int((y_te == 0).sum()), "seed": seed},
    ]
    fit_df = pd.DataFrame(fit_lineage)
    fit_df.to_csv(tables_dir / "fit_lineage.csv", index=False)
    _to_latex_booktabs(fit_df, "Chronological fit-stage lineage (zero overlap across fitting, calibration, and testing).", "tab:fit_lineage_v2", tables_dir / "table_fit_lineage.tex")

    # Save test predictions for independent reproducibility
    pred_out = test_df[["cell_id", "acq_date", "latitude", "longitude", TARGET_COL, WEIGHT_COL]].copy()
    pred_out["raw_score"] = principal_res["test_raw_probs"].astype(np.float32)
    pred_out["calibrated_prob"] = principal_res["test_cal_probs"].astype(np.float32)
    pred_out["pred_balanced"] = (principal_res["test_cal_probs"] >= principal_res["thr_balanced"]).astype(np.int8)
    pred_out.to_parquet(results_v2_dir / "test_predictions_v2.parquet", index=False)

    # Free heavy non-XGB models before running secondary experiments
    xgb_model = results_by_model["XGBoost"]["estimator"]
    xgb_test_auc = results_by_model["XGBoost"]["test_raw_metrics"]["roc_auc"]
    stack_model = results_by_model["Forward Stack"]["estimator"]
    del results_by_model
    gc.collect()

    # 10. Secondary experiments: Sampling comparison (R08), Ablations (R08/R05), LOZO (R10), SHAP (R12)
    ru_neg = pd.read_parquet(data_v2_dir / "ru_train_controls_v2.parquet")
    run_sampling_comparison(cfg, df_all, ru_neg, test_df, gpu_map["xgboost"], tables_dir, figures_dir)
    del ru_neg
    gc.collect()

    run_ablations(cfg, xgb_model, xgb_test_auc, X_tr, y_tr, X_te, y_te, gpu_map["xgboost"], tables_dir, figures_dir)
    run_lozo_spatial_cv(cfg, df_all, gpu_map["xgboost"], tables_dir, figures_dir)
    run_shap_analysis(cfg, stack_model, xgb_model, X_tr, X_te, tables_dir, figures_dir)

    run_manifest = {
        "principal_model": principal_name,
        "principal_val_roc_auc": principal_res["val_roc_auc"],
        "principal_test_metrics": principal_res["test_cal_balanced"],
        "ece_raw_uniform10": ece_raw,
        "ece_cal_uniform10": ece_cal,
        "ece_cal_quantile10": ece_q10,
        "gpu_used": gpu_map,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
            "catboost": catboost.__version__,
            "shap": shap.__version__,
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (results_v2_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    logger.info(f"Training & full evaluation complete in {run_manifest['elapsed_seconds']}s!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--shap-only", action="store_true", help="Run SHAP and manifest using saved v2 models")
    args = parser.parse_args()
    main(args.config, shap_only=args.shap_only)
