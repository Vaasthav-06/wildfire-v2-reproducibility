"""Research V5 calibration, threshold selection, statistical validation, and SHAP evaluation.

Strict V5 pre-training & chronological isolation rules:
- Never fits any predictive model (only post-hoc calibrators on `cal` raw scores).
- Calibrator candidates (`isotonic`, `platt`) are fitted and selected strictly on `cal`
  (`2023-10-01..2023-12-31`).
- Operating thresholds (`thr_balanced`, `thr_high_prec`) are selected strictly on
  `val` (`2023-01-01..2023-09-30`) probabilities transformed through the frozen `cal`
  winning calibrator.
- Holdout `test` (`2024-01-01..2025-12-31`) is scored only once post-training via
  `raw -> frozen cal calibrator -> frozen calibrated val thresholds`.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.v5.spatial_v5 import ZONE_ORDER, compute_regional_classification_metrics

DEFAULT_EVAL_CONFIG_PATH = Path("research_v5/configs/evaluation.yaml")
DEFAULT_RESULTS_DIR = Path("research_v5/results")

DEFAULT_SEASONS: dict[str, tuple[int, ...]] = {
    "Winter_DJF": (12, 1, 2),
    "Pre_Monsoon_MAM": (3, 4, 5),
    "Monsoon_JJAS": (6, 7, 8, 9),
    "Post_Monsoon_ON": (10, 11),
}

SCHEMA_FILENAMES: dict[str, str] = {
    "final_metrics": "final_metrics.schema.json",
    "regional_metrics": "regional_metrics.schema.json",
    "seasonal_metrics": "seasonal_metrics.schema.json",
    "calibration_metrics": "calibration_metrics.schema.json",
}


def load_evaluation_config(
    config_path: Path | str = DEFAULT_EVAL_CONFIG_PATH,
) -> dict[str, Any]:
    """Load and validate `research_v5/configs/evaluation.yaml`."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation config not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for key in ("calibration", "threshold_selection", "bootstrap", "regimes", "seasons"):
        if key not in cfg:
            raise ValueError(f"Missing required section `{key}` in {path}")
    return cfg


def _validate_binary_scores(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    sample_weight: np.ndarray | pd.Series | None = None,
    require_both_classes: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s):
        raise ValueError("y_true and scores must be 1D arrays of equal length")
    if len(y) == 0:
        raise ValueError("Empty evaluation array provided")
    if not np.isfinite(s).all():
        raise ValueError("Non-finite prediction scores encountered")
    uniq = set(np.unique(y).tolist())
    if not uniq.issubset({0, 1}):
        raise ValueError(f"y_true must contain binary labels {{0, 1}}, got {sorted(uniq)}")
    if require_both_classes and len(uniq) < 2:
        raise ValueError("Both positive (1) and negative (0) classes are required")

    w: np.ndarray | None = None
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float64)
        if w.ndim != 1 or len(w) != len(y):
            raise ValueError("sample_weight must have same length as y_true")
        if not np.isfinite(w).all() or (w < 0).any() or float(w.sum()) <= 0.0:
            raise ValueError("sample_weight must be finite, non-negative, and sum > 0")
    return y, s, w


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Transform probability-scale raw scores in [0, 1] to finite log-odds for Platt scaling."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def compute_ece_and_bins(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    n_bins: int = 10,
    strategy: str = "uniform10",
    sample_weight: np.ndarray | pd.Series | None = None,
    dataset_regime: str = "balanced_1to1",
    calibration_state: str = "raw",
) -> pd.DataFrame:
    """Compute reliability bins, ECE, and Brier matching `calibration_metrics.schema.json`."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    y, p, w = _validate_binary_scores(y_true, y_prob, sample_weight=sample_weight, require_both_classes=False)
    p = np.clip(p, 0.0, 1.0)
    w_eff = np.ones(len(y), dtype=np.float64) if w is None else w

    strat_norm = str(strategy).lower()
    if strat_norm in ("uniform", f"uniform{n_bins}", "uniform10"):
        strategy_label = f"uniform{n_bins}"
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strat_norm in ("quantile", f"quantile{n_bins}", "quantile10"):
        strategy_label = f"quantile{n_bins}"
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = 0.0
        edges[-1] = 1.0
    else:
        raise ValueError(f"Unsupported ECE strategy: {strategy}")

    overall_brier = float(brier_score_loss(y, p, sample_weight=w))
    total_weight = float(w_eff.sum())
    rows: list[dict[str, Any]] = []
    overall_ece = 0.0

    for b in range(n_bins):
        lo = float(edges[b])
        hi = float(edges[b + 1])
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)

        cnt = int(mask.sum())
        if cnt == 0 or float(w_eff[mask].sum()) <= 0.0:
            rows.append(
                {
                    "dataset_regime": str(dataset_regime),
                    "calibration_state": str(calibration_state),
                    "strategy": strategy_label,
                    "bin": int(b + 1),
                    "bin_low": round(lo, 6),
                    "bin_high": round(hi, 6),
                    "count": int(cnt),
                    "mean_pred": float("nan"),
                    "observed_pos_frac": float("nan"),
                    "abs_gap": float("nan"),
                    "overall_ece": 0.0,
                    "overall_brier": overall_brier,
                }
            )
            continue

        wm = w_eff[mask]
        bin_w = float(wm.sum())
        mp = float(np.average(p[mask], weights=wm))
        of = float(np.average(y[mask], weights=wm))
        gap = abs(of - mp)
        overall_ece += (bin_w / total_weight) * gap
        rows.append(
            {
                "dataset_regime": str(dataset_regime),
                "calibration_state": str(calibration_state),
                "strategy": strategy_label,
                "bin": int(b + 1),
                "bin_low": round(lo, 6),
                "bin_high": round(hi, 6),
                "count": cnt,
                "mean_pred": round(mp, 6),
                "observed_pos_frac": round(of, 6),
                "abs_gap": round(gap, 6),
                "overall_ece": 0.0,
                "overall_brier": overall_brier,
            }
        )

    df_bins = pd.DataFrame(rows)
    df_bins["overall_ece"] = float(overall_ece)
    df_bins["overall_brier"] = float(overall_brier)
    return df_bins


def fit_and_select_calibrator(
    y_cal: np.ndarray | pd.Series,
    raw_cal: np.ndarray | pd.Series,
    methods: Sequence[str] = ("isotonic", "platt"),
    selection_metric: str = "brier",
    weights_cal: np.ndarray | pd.Series | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Fit candidate post-hoc calibrators strictly on `cal` raw scores and select winner.

    Returns a dictionary containing `winner_method`, `calibrator_bundle`, `cal_comparison`,
    and per-method `cal_metrics` (`brier`, `ece_uniform10`, `ece_quantile10`).
    """
    y, raw, w = _validate_binary_scores(
        y_cal, raw_cal, sample_weight=weights_cal, require_both_classes=True
    )
    if selection_metric not in ("brier", "ece_uniform10", "ece_quantile10"):
        raise ValueError(f"Unsupported selection_metric: {selection_metric}")
    if not methods:
        raise ValueError("At least one calibration method must be specified")

    fitted: dict[str, Any] = {}
    comparison: dict[str, dict[str, float]] = {}

    for method in methods:
        m = str(method).lower()
        if m == "isotonic":
            cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            cal.fit(raw, y, sample_weight=w)
            cal_probs = np.clip(cal.predict(raw), 0.0, 1.0)
        elif m == "platt":
            logits = _safe_logit(raw).reshape(-1, 1)
            cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            cal.fit(logits, y, sample_weight=w)
            cal_probs = np.clip(cal.predict_proba(logits)[:, 1], 0.0, 1.0)
        else:
            raise ValueError(f"Unsupported calibration method: {method}")

        u_bins = compute_ece_and_bins(
            y, cal_probs, n_bins=n_bins, strategy="uniform10", sample_weight=w,
            dataset_regime="cal", calibration_state=m,
        )
        q_bins = compute_ece_and_bins(
            y, cal_probs, n_bins=n_bins, strategy="quantile10", sample_weight=w,
            dataset_regime="cal", calibration_state=m,
        )
        brier = float(u_bins["overall_brier"].iloc[0])
        ece_u = float(u_bins["overall_ece"].iloc[0])
        ece_q = float(q_bins["overall_ece"].iloc[0])
        fitted[m] = cal
        comparison[m] = {
            "brier": brier,
            "ece_uniform10": ece_u,
            "ece_quantile10": ece_q,
        }

    # Also compute raw `cal` baseline metrics for diagnostic audit
    raw_u = compute_ece_and_bins(
        y, np.clip(raw, 0.0, 1.0), n_bins=n_bins, strategy="uniform10", sample_weight=w,
        dataset_regime="cal", calibration_state="raw",
    )
    raw_q = compute_ece_and_bins(
        y, np.clip(raw, 0.0, 1.0), n_bins=n_bins, strategy="quantile10", sample_weight=w,
        dataset_regime="cal", calibration_state="raw",
    )
    raw_baseline = {
        "brier": float(raw_u["overall_brier"].iloc[0]),
        "ece_uniform10": float(raw_u["overall_ece"].iloc[0]),
        "ece_quantile10": float(raw_q["overall_ece"].iloc[0]),
    }

    tie_metric = "ece_uniform10" if selection_metric == "brier" else "brier"
    winner_method = min(
        comparison.keys(),
        key=lambda m: (comparison[m][selection_metric], comparison[m][tie_metric], m),
    )

    calibrator_bundle = {
        "method": winner_method,
        "calibrator": fitted[winner_method],
        "fit_split": "cal",
        "selection_metric": selection_metric,
        "cal_comparison": comparison,
        "cal_raw_baseline": raw_baseline,
    }
    return {
        "winner_method": winner_method,
        "winner_calibrator": fitted[winner_method],
        "selection_metric": selection_metric,
        "cal_comparison": comparison,
        "cal_raw_baseline": raw_baseline,
        "fitted_calibrators": fitted,
        "calibrator_bundle": calibrator_bundle,
    }


def apply_calibrator(
    calibrator_bundle: dict[str, Any] | Any,
    raw_scores: np.ndarray | pd.Series,
) -> np.ndarray:
    """Transform raw model probability scores using a frozen `cal` calibrator."""
    s = np.asarray(raw_scores, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError("raw_scores must be a 1D array")
    if not np.isfinite(s).all():
        raise ValueError("raw_scores contains non-finite values")

    if isinstance(calibrator_bundle, dict):
        if "calibrator_bundle" in calibrator_bundle:
            bundle = calibrator_bundle["calibrator_bundle"]
        else:
            bundle = calibrator_bundle
        method = str(bundle["method"]).lower()
        cal = bundle["calibrator"]
    elif isinstance(calibrator_bundle, IsotonicRegression):
        method = "isotonic"
        cal = calibrator_bundle
    elif isinstance(calibrator_bundle, LogisticRegression):
        method = "platt"
        cal = calibrator_bundle
    else:
        raise TypeError(f"Unsupported calibrator_bundle type: {type(calibrator_bundle)}")

    if method == "raw":
        return np.clip(s, 0.0, 1.0)
    if method == "isotonic":
        return np.clip(np.asarray(cal.predict(s), dtype=np.float64), 0.0, 1.0)
    if method == "platt":
        logits = _safe_logit(s).reshape(-1, 1)
        return np.clip(np.asarray(cal.predict_proba(logits)[:, 1], dtype=np.float64), 0.0, 1.0)
    raise ValueError(f"Unsupported calibrator method: {method}")


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float,
    sample_weight: np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    """Compute discrimination, calibration, and confusion metrics at one operating threshold."""
    y, p, w = _validate_binary_scores(y_true, y_prob, sample_weight=sample_weight, require_both_classes=False)
    p = np.clip(p, 0.0, 1.0)
    preds = (p >= float(threshold)).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()

    if w is not None:
        neg_mask = y == 0
        w_neg_tot = float(w[neg_mask].sum())
        w_fp = float(w[neg_mask & (preds == 1)].sum())
        fpr = float(w_fp / w_neg_tot) if w_neg_tot > 0.0 else 0.0
    else:
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    both_classes = len(np.unique(y)) >= 2
    roc_auc = float(roc_auc_score(y, p, sample_weight=w)) if both_classes else float("nan")
    pr_auc = float(average_precision_score(y, p, sample_weight=w)) if both_classes else float("nan")
    ece_df = compute_ece_and_bins(y, p, n_bins=10, strategy="uniform10", sample_weight=w)
    brier = float(ece_df["overall_brier"].iloc[0])
    ece_u10 = float(ece_df["overall_ece"].iloc[0])

    return {
        "n_rows": int(len(y)),
        "positives": int((y == 1).sum()),
        "controls": int((y == 0).sum()),
        "threshold_value": float(threshold),
        "roc_auc": roc_auc,
        "pr_auc_ap": pr_auc,
        "brier": brier,
        "ece_uniform10": ece_u10,
        "accuracy": float(accuracy_score(y, preds, sample_weight=w)),
        "precision": float(precision_score(y, preds, sample_weight=w, zero_division=0)),
        "recall": float(recall_score(y, preds, sample_weight=w, zero_division=0)),
        "f1": float(f1_score(y, preds, sample_weight=w, zero_division=0)),
        "fpr": fpr,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def select_thresholds_on_val(
    y_val: np.ndarray | pd.Series,
    cal_probs_val: np.ndarray | pd.Series,
    min_precision: float = 0.85,
    weights_val: np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    """Select `thr_balanced` (F1-max) and `thr_high_prec` (min precision >= target) strictly on calibrated `val`."""
    y, p, w = _validate_binary_scores(
        y_val, cal_probs_val, sample_weight=weights_val, require_both_classes=True
    )
    p = np.clip(p, 0.0, 1.0)

    precision, recall, thresholds = precision_recall_curve(y, p, sample_weight=w)
    p_cut = precision[:-1]
    r_cut = recall[:-1]

    f1_arr = np.divide(
        2.0 * p_cut * r_cut,
        p_cut + r_cut,
        out=np.zeros_like(p_cut),
        where=(p_cut + r_cut) > 0.0,
    )
    thr_balanced = float(thresholds[int(np.argmax(f1_arr))]) if len(thresholds) > 0 else 0.5

    eligible = np.flatnonzero(p_cut >= float(min_precision))
    if len(eligible) > 0:
        best_idx = eligible[int(np.argmax(r_cut[eligible]))]
        thr_high_prec = float(thresholds[best_idx])
        hp_achievable = True
    else:
        thr_high_prec = float(thresholds[int(np.argmax(p_cut))]) if len(thresholds) > 0 else 0.5
        hp_achievable = False

    val_bal = compute_classification_metrics(y, p, thr_balanced, sample_weight=w)
    val_hp = compute_classification_metrics(y, p, thr_high_prec, sample_weight=w)

    return {
        "split": "val",
        "score_scale": "calibrated_via_cal_winner",
        "min_precision_target": float(min_precision),
        "high_prec_achievable": bool(hp_achievable),
        "thr_balanced": float(thr_balanced),
        "thr_high_prec": float(thr_high_prec),
        "val_metrics_balanced": val_bal,
        "val_metrics_high_prec": val_hp,
    }


def build_year_month_zone_blocks(
    acq_dates: pd.Series | np.ndarray,
    zones: pd.Series | np.ndarray,
) -> np.ndarray:
    """Construct canonical `year_month_x_zone` block identifiers for spatial-temporal bootstrap."""
    dt = pd.to_datetime(acq_dates)
    ym = dt.dt.to_period("M").astype(str) if isinstance(dt, pd.Series) else pd.Series(dt).dt.to_period("M").astype(str)
    z = pd.Series(zones).astype(str).reset_index(drop=True)
    return (ym.reset_index(drop=True) + "__" + z).to_numpy(dtype=object)


def block_bootstrap_auc_ci(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    block_ids: np.ndarray | pd.Series,
    sample_weight: np.ndarray | pd.Series | None = None,
    n_boot: int = 500,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Vectorized block-bootstrap 95% confidence intervals for ROC-AUC and PR-AUC (AP).

    Pre-sorts predictions once in descending order so each bootstrap replicate computes
    exact weighted ROC-AUC and Average Precision in O(N) via `np.cumsum` without
    re-sorting or concatenating 500k-row arrays.
    """
    y, p, w = _validate_binary_scores(
        y_true, y_prob, sample_weight=sample_weight, require_both_classes=True
    )
    b_arr = np.asarray(block_ids)
    if b_arr.ndim != 1 or len(b_arr) != len(y):
        raise ValueError("block_ids must be a 1D array matching y_true length")

    _, block_idx = np.unique(b_arr.astype(str), return_inverse=True)
    n_blocks = int(block_idx.max()) + 1
    if n_blocks < 2:
        raise ValueError(f"At least 2 independent blocks are required for bootstrap, got {n_blocks}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    w_base = np.ones(len(y), dtype=np.float64) if w is None else w

    # Sort descending by predicted score once (mergesort preserves deterministic tie handling)
    order = np.argsort(-p, kind="mergesort")
    p_s = p[order]
    y_s = y[order].astype(np.float64)
    ny_s = 1.0 - y_s
    w_s = w_base[order]
    b_s = block_idx[order]
    distinct = np.r_[np.flatnonzero(np.diff(p_s)), len(p_s) - 1]

    def _fast_roc_ap(w_eff: np.ndarray) -> tuple[float, float] | None:
        tp = np.cumsum(y_s * w_eff)[distinct]
        fp = np.cumsum(ny_s * w_eff)[distinct]
        tot_p = float(tp[-1])
        tot_n = float(fp[-1])
        if tot_p <= 0.0 or tot_n <= 0.0:
            return None
        tpr = np.r_[0.0, tp / tot_p]
        fpr = np.r_[0.0, fp / tot_n]
        roc = float(np.trapz(tpr, fpr))

        denom = tp + fp
        pos_denom = denom > 0.0
        tp_v = tp[pos_denom]
        denom_v = denom[pos_denom]
        rec = tp_v / tot_p
        prec = tp_v / denom_v
        ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
        return roc, ap

    point_res = _fast_roc_ap(w_s)
    if point_res is None:
        raise ValueError("Cannot compute AUC with zero positive or negative weight")

    rng = np.random.default_rng(int(seed))
    roc_vals: list[float] = []
    ap_vals: list[float] = []

    for _ in range(int(n_boot)):
        counts = np.bincount(rng.integers(0, n_blocks, size=n_blocks), minlength=n_blocks).astype(np.float64)
        w_eff = w_s * counts[b_s]
        res = _fast_roc_ap(w_eff)
        if res is not None:
            roc_vals.append(res[0])
            ap_vals.append(res[1])

    if not roc_vals:
        raise ValueError("All bootstrap replicates collapsed to a single class")

    alpha = (1.0 - float(confidence_level)) / 2.0
    q_low = 100.0 * alpha
    q_high = 100.0 * (1.0 - alpha)
    roc_lo, roc_hi = np.percentile(roc_vals, [q_low, q_high])
    ap_lo, ap_hi = np.percentile(ap_vals, [q_low, q_high])

    return {
        "roc_auc": float(point_res[0]),
        "roc_auc_ci_low": float(roc_lo),
        "roc_auc_ci_high": float(roc_hi),
        "pr_auc_ap": float(point_res[1]),
        "pr_auc_ci_low": float(ap_lo),
        "pr_auc_ci_high": float(ap_hi),
        "n_blocks": int(n_blocks),
        "valid_replicates": int(len(roc_vals)),
        "requested_replicates": int(n_boot),
    }


def compute_monthly_and_seasonal_metrics(
    df_meta: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float,
    dataset_regime: str,
    sample_weight: np.ndarray | pd.Series | None = None,
    seasons_cfg: dict[str, Sequence[int]] | None = None,
) -> pd.DataFrame:
    """Compute monthly (`YYYY-MM`) and India fire-season metrics matching `seasonal_metrics.schema.json`."""
    if "acq_date" not in df_meta.columns:
        raise ValueError("df_meta must contain `acq_date` column")
    y, p, w = _validate_binary_scores(y_true, y_prob, sample_weight=sample_weight, require_both_classes=False)
    if len(df_meta) != len(y):
        raise ValueError("df_meta length must match y_true length")

    dates = pd.to_datetime(df_meta["acq_date"])
    ym_series = dates.dt.to_period("M").astype(str).to_numpy()
    month_nums = dates.dt.month.to_numpy(dtype=np.int32)
    seasons = seasons_cfg or DEFAULT_SEASONS

    rows: list[dict[str, Any]] = []

    def _summarize(period_type: str, period_label: str, mask: np.ndarray) -> dict[str, Any]:
        w_sub = None if w is None else w[mask]
        m = compute_classification_metrics(y[mask], p[mask], threshold, sample_weight=w_sub)
        return {
            "period_type": period_type,
            "period_label": str(period_label),
            "dataset_regime": str(dataset_regime),
            "n_rows": m["n_rows"],
            "positives": m["positives"],
            "controls": m["controls"],
            "roc_auc": m["roc_auc"],
            "pr_auc_ap": m["pr_auc_ap"],
            "brier": m["brier"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "fpr": m["fpr"],
        }

    for ym in sorted(set(ym_series.tolist())):
        mask = ym_series == ym
        if mask.any():
            rows.append(_summarize("monthly", ym, mask))

    for sname, month_list in seasons.items():
        mask = np.isin(month_nums, list(month_list))
        if mask.any():
            rows.append(_summarize("seasonal", sname, mask))

    cols = [
        "period_type",
        "period_label",
        "dataset_regime",
        "n_rows",
        "positives",
        "controls",
        "roc_auc",
        "pr_auc_ap",
        "brier",
        "precision",
        "recall",
        "f1",
        "fpr",
    ]
    return pd.DataFrame(rows, columns=cols)


def compute_regional_metrics_table(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    zones: np.ndarray | pd.Series,
    threshold: float,
    dataset_regime: str,
    sample_weight: np.ndarray | pd.Series | None = None,
) -> pd.DataFrame:
    """Compute per-zone metrics via `spatial_v5.compute_regional_classification_metrics`."""
    df_reg = compute_regional_classification_metrics(
        y_true=y_true,
        probs=y_prob,
        zones=zones,
        threshold=threshold,
        sample_weights=None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64),
        dataset_regime=dataset_regime,
    )
    cols = [
        "zone",
        "dataset_regime",
        "n_rows",
        "positives",
        "controls",
        "prevalence",
        "roc_auc",
        "pr_auc_ap",
        "brier",
        "precision",
        "recall",
        "f1",
        "fpr",
        "tp",
        "fp",
        "fn",
        "tn",
    ]
    return df_reg[cols] if not df_reg.empty else pd.DataFrame(columns=cols)


def compute_treeshap_summary(
    model: Any,
    X_bg: pd.DataFrame | np.ndarray,
    X_eval: pd.DataFrame | np.ndarray,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Compute TreeSHAP global feature importance summary.

    Uses native `xgboost.Booster.predict(..., pred_contribs=True)` for XGBoost models
    to avoid the `xgboost>=3.x` / `shap==0.49.1` `base_score` string-parsing bug, and
    falls back to `shap.TreeExplainer` for non-XGBoost tree models.
    """
    feat_list = list(feature_names)
    X_bg_df = X_bg[feat_list] if isinstance(X_bg, pd.DataFrame) else pd.DataFrame(X_bg, columns=feat_list)
    X_eval_df = X_eval[feat_list] if isinstance(X_eval, pd.DataFrame) else pd.DataFrame(X_eval, columns=feat_list)

    xgb_booster: Any = None
    try:
        import xgboost as xgb

        if isinstance(model, xgb.Booster):
            xgb_booster = model
        elif hasattr(model, "get_booster") and isinstance(model, xgb.XGBModel):
            xgb_booster = model.get_booster()
    except ImportError:
        xgb_booster = None

    if xgb_booster is not None:
        import xgboost as xgb

        dmat = xgb.DMatrix(X_eval_df.to_numpy(dtype=np.float32), feature_names=feat_list)
        contribs = xgb_booster.predict(dmat, pred_contribs=True)
        arr = np.asarray(contribs[:, :-1], dtype=np.float64)
    else:
        import shap

        try:
            explainer = shap.TreeExplainer(model, data=X_bg_df)
            shap_vals = explainer.shap_values(X_eval_df, check_additivity=False)
        except Exception:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_eval_df, check_additivity=False)

        if isinstance(shap_vals, list):
            arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0], dtype=np.float64)
        else:
            arr = np.asarray(shap_vals, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]

    if arr.ndim != 2 or arr.shape[1] != len(feat_list):
        raise ValueError(f"Unexpected SHAP array shape {arr.shape} for {len(feat_list)} features")

    mean_abs = np.mean(np.abs(arr), axis=0)
    mean_signed = np.mean(arr, axis=0)
    std_signed = np.std(arr, axis=0)

    out = pd.DataFrame(
        {
            "feature": feat_list,
            "mean_abs_shap": mean_abs.astype(np.float64),
            "mean_shap": mean_signed.astype(np.float64),
            "std_shap": std_signed.astype(np.float64),
        }
    ).sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1, dtype=np.int64)
    return out[["rank", "feature", "mean_abs_shap", "mean_shap", "std_shap"]]


def save_reliability_diagram_plot(
    calibration_df: pd.DataFrame,
    out_path: Path | str,
    strategy: str = "uniform10",
) -> Path:
    """Render and save a multi-regime reliability diagram PNG from `calibration_metrics` bins."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = calibration_df.loc[calibration_df["strategy"].astype(str) == str(strategy)].copy()
    if sub.empty:
        raise ValueError(f"No rows found in calibration_df for strategy={strategy!r}")

    regimes = list(dict.fromkeys(sub["dataset_regime"].astype(str).tolist()))
    n_cols = len(regimes)
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5), squeeze=False)

    palette = {"raw": "#7f7f7f", "isotonic": "#1f77b4", "platt": "#d62728"}
    for ax, regime in zip(axes[0], regimes):
        r_df = sub.loc[sub["dataset_regime"].astype(str) == regime]
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="black", linewidth=1.0, label="Perfect (y=x)")
        for state in ("raw", "isotonic", "platt"):
            s_df = r_df.loc[r_df["calibration_state"].astype(str) == state].dropna(
                subset=["mean_pred", "observed_pos_frac"]
            )
            if s_df.empty:
                continue
            ece_val = float(s_df["overall_ece"].iloc[0])
            brier_val = float(s_df["overall_brier"].iloc[0])
            ax.plot(
                s_df["mean_pred"].to_numpy(dtype=np.float64),
                s_df["observed_pos_frac"].to_numpy(dtype=np.float64),
                marker="o",
                linewidth=1.8,
                color=palette.get(state),
                label=f"{state} (ECE={ece_val:.4f}, Brier={brier_val:.4f})",
            )
        ax.set_title(f"Reliability ({regime}, {strategy})")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive fraction")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=150)
    plt.close(fig)
    return out_p


def validate_dataframe_against_schema(
    df: pd.DataFrame,
    schema_path: Path | str,
) -> None:
    """Validate DataFrame columns, order, nullability, and enums against a JSON schema file."""
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    expected_cols = [col["name"] for col in schema["columns"]]
    if list(df.columns) != expected_cols:
        raise ValueError(
            f"Schema column mismatch for {schema_path}: expected {expected_cols}, got {list(df.columns)}"
        )
    if len(df) == 0:
        raise ValueError(f"Empty DataFrame for schema {schema_path}")

    for col_spec in schema["columns"]:
        name = col_spec["name"]
        nullable = bool(col_spec.get("nullable", False))
        series = df[name]
        if not nullable and series.isna().any():
            raise ValueError(f"Non-nullable column `{name}` contains NaN/null values in {schema_path}")
        if "enum" in col_spec:
            allowed = set(col_spec["enum"])
            actual = set(series.dropna().astype(str).unique().tolist())
            if not actual.issubset(allowed):
                raise ValueError(
                    f"Column `{name}` has disallowed values {actual - allowed} (allowed: {allowed})"
                )
        dtype = col_spec["dtype"]
        if dtype == "int64" and not pd.api.types.is_integer_dtype(series):
            raise ValueError(f"Column `{name}` expected integer dtype, got {series.dtype}")
        if dtype == "float64" and not pd.api.types.is_numeric_dtype(series):
            raise ValueError(f"Column `{name}` expected numeric dtype, got {series.dtype}")


def build_final_metrics_row(
    *,
    dataset_version: str,
    comparison_cohort: str,
    dataset_regime: str,
    model_name: str,
    calibration_method: str,
    threshold_name: str,
    threshold_value: float,
    metrics_dict: dict[str, Any],
    ci_dict: dict[str, Any],
) -> dict[str, Any]:
    """Assemble one row matching `final_metrics.schema.json`."""
    return {
        "dataset_version": str(dataset_version),
        "comparison_cohort": str(comparison_cohort),
        "dataset_regime": str(dataset_regime),
        "model": str(model_name),
        "calibration_method": str(calibration_method),
        "threshold_name": str(threshold_name),
        "threshold_value": float(threshold_value),
        "n_rows": int(metrics_dict["n_rows"]),
        "positives": int(metrics_dict["positives"]),
        "controls": int(metrics_dict["controls"]),
        "roc_auc": float(metrics_dict["roc_auc"]),
        "roc_auc_ci_low": float(ci_dict["roc_auc_ci_low"]),
        "roc_auc_ci_high": float(ci_dict["roc_auc_ci_high"]),
        "pr_auc_ap": float(metrics_dict["pr_auc_ap"]),
        "pr_auc_ci_low": float(ci_dict["pr_auc_ci_low"]),
        "pr_auc_ci_high": float(ci_dict["pr_auc_ci_high"]),
        "brier": float(metrics_dict["brier"]),
        "ece_uniform10": float(metrics_dict["ece_uniform10"]),
        "accuracy": float(metrics_dict["accuracy"]),
        "precision": float(metrics_dict["precision"]),
        "recall": float(metrics_dict["recall"]),
        "f1": float(metrics_dict["f1"]),
        "fpr": float(metrics_dict["fpr"]),
        "tp": int(metrics_dict["tp"]),
        "fp": int(metrics_dict["fp"]),
        "fn": int(metrics_dict["fn"]),
        "tn": int(metrics_dict["tn"]),
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def run_synthetic_dry_run(
    cfg: dict[str, Any] | None = None,
    schemas_dir: Path | str = DEFAULT_RESULTS_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Exercise full V5 calibration, val-thresholding, bootstrap, and schema validation on synthetic data.

    Writes strictly to a temporary directory (`tempfile.TemporaryDirectory`) and never touches
    `data/v5` test labels, predictive models, or `research_v5/results/`.
    """
    if cfg is None:
        cfg = load_evaluation_config()

    rng = np.random.default_rng(int(seed))
    cal_cfg = cfg["calibration"]
    thr_cfg = cfg["threshold_selection"]
    boot_cfg = cfg["bootstrap"]
    seasons_cfg = cfg.get("seasons", DEFAULT_SEASONS)

    def _make_split_synthetic(
        start: str, end: str, n_rows: int, pos_rate: float, miscal_shift: float = 0.35
    ) -> dict[str, Any]:
        days = pd.date_range(start, end, freq="D")
        acq_dates = pd.to_datetime(rng.choice(days, size=n_rows, replace=True))
        zones = rng.choice(ZONE_ORDER, size=n_rows, replace=True)
        signal = rng.normal(0.0, 1.5, size=n_rows)
        true_logit = signal + np.log(pos_rate / (1.0 - pos_rate))
        true_p = _sigmoid(true_logit)
        y = rng.binomial(1, true_p).astype(np.int32)
        # Deliberately miscalibrated raw model scores so calibration meaningfully adjusts Brier/ECE
        raw_scores = np.clip(_sigmoid(0.75 * true_logit + miscal_shift), 1e-5, 1.0 - 1e-5)
        return {
            "acq_date": acq_dates,
            "zone": zones,
            "y": y,
            "raw": raw_scores,
        }

    syn_cal = _make_split_synthetic("2023-10-01", "2023-12-31", n_rows=4000, pos_rate=0.50)
    syn_val = _make_split_synthetic("2023-01-01", "2023-09-30", n_rows=8000, pos_rate=0.50)
    syn_test_bal = _make_split_synthetic("2024-01-01", "2025-12-31", n_rows=12000, pos_rate=0.50)
    syn_test_bg = _make_split_synthetic("2024-01-01", "2025-12-31", n_rows=12000, pos_rate=0.08)
    syn_test_bg_weights = np.where(
        syn_test_bg["y"] == 1, 1.0, rng.uniform(4.0, 10.0, size=12000)
    ).astype(np.float64)

    # 1. Fit candidate calibrators strictly on `cal`
    cal_res = fit_and_select_calibrator(
        y_cal=syn_cal["y"],
        raw_cal=syn_cal["raw"],
        methods=cal_cfg.get("methods_candidate_on_cal", ["isotonic", "platt"]),
        selection_metric=cal_cfg.get("selection_metric_on_cal", "brier"),
        n_bins=int(cal_cfg.get("ece_bins", 10)),
    )
    winner = cal_res["winner_method"]

    # 2. Transform `val` through frozen `cal` winner & pick thresholds on calibrated `val`
    val_cal_probs = apply_calibrator(cal_res, syn_val["raw"])
    thr_res = select_thresholds_on_val(
        y_val=syn_val["y"],
        cal_probs_val=val_cal_probs,
        min_precision=float(thr_cfg.get("min_precision", 0.85)),
    )

    final_rows: list[dict[str, Any]] = []
    regional_frames: list[pd.DataFrame] = []
    seasonal_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []

    regimes_data = [
        ("balanced_1to1", "v5_clean_1to1_comparable", syn_test_bal, None),
        ("prevalence_background", "v5_prevalence_background", syn_test_bg, syn_test_bg_weights),
    ]

    for regime_name, cohort_name, sdata, sw in regimes_data:
        raw_t = sdata["raw"]
        probs_by_state = {
            "raw": raw_t,
            "isotonic": apply_calibrator(
                {"method": "isotonic", "calibrator": cal_res["fitted_calibrators"]["isotonic"]}, raw_t
            ),
            "platt": apply_calibrator(
                {"method": "platt", "calibrator": cal_res["fitted_calibrators"]["platt"]}, raw_t
            ),
        }
        cal_t = probs_by_state[winner]

        blocks = build_year_month_zone_blocks(sdata["acq_date"], sdata["zone"])
        ci_res = block_bootstrap_auc_ci(
            y_true=sdata["y"],
            y_prob=cal_t,
            block_ids=blocks,
            sample_weight=sw,
            n_boot=int(boot_cfg.get("iterations", 500)),
            seed=int(boot_cfg.get("seed", 42)),
            confidence_level=float(boot_cfg.get("confidence_level", 0.95)),
        )

        for thr_name, thr_val in (
            ("thr_balanced", thr_res["thr_balanced"]),
            ("thr_high_prec", thr_res["thr_high_prec"]),
        ):
            m = compute_classification_metrics(sdata["y"], cal_t, thr_val, sample_weight=sw)
            final_rows.append(
                build_final_metrics_row(
                    dataset_version="v5_clean",
                    comparison_cohort=cohort_name,
                    dataset_regime=regime_name,
                    model_name="synthetic_dry_run_model",
                    calibration_method=winner,
                    threshold_name=thr_name,
                    threshold_value=thr_val,
                    metrics_dict=m,
                    ci_dict=ci_res,
                )
            )

        regional_frames.append(
            compute_regional_metrics_table(
                y_true=sdata["y"],
                y_prob=cal_t,
                zones=sdata["zone"],
                threshold=thr_res["thr_balanced"],
                dataset_regime=regime_name,
                sample_weight=sw,
            )
        )
        seasonal_frames.append(
            compute_monthly_and_seasonal_metrics(
                df_meta=pd.DataFrame({"acq_date": sdata["acq_date"]}),
                y_true=sdata["y"],
                y_prob=cal_t,
                threshold=thr_res["thr_balanced"],
                dataset_regime=regime_name,
                sample_weight=sw,
                seasons_cfg=seasons_cfg,
            )
        )
        for state_name, state_probs in probs_by_state.items():
            for strat in cal_cfg.get("ece_strategies", ["uniform10", "quantile10"]):
                calibration_frames.append(
                    compute_ece_and_bins(
                        y_true=sdata["y"],
                        y_prob=state_probs,
                        n_bins=int(cal_cfg.get("ece_bins", 10)),
                        strategy=strat,
                        sample_weight=sw,
                        dataset_regime=regime_name,
                        calibration_state=state_name,
                    )
                )

    final_df = pd.DataFrame(final_rows)
    regional_df = pd.concat(regional_frames, ignore_index=True)
    seasonal_df = pd.concat(seasonal_frames, ignore_index=True)
    calibration_df = pd.concat(calibration_frames, ignore_index=True)

    schemas_p = Path(schemas_dir)
    validate_dataframe_against_schema(final_df, schemas_p / SCHEMA_FILENAMES["final_metrics"])
    validate_dataframe_against_schema(regional_df, schemas_p / SCHEMA_FILENAMES["regional_metrics"])
    validate_dataframe_against_schema(seasonal_df, schemas_p / SCHEMA_FILENAMES["seasonal_metrics"])
    validate_dataframe_against_schema(calibration_df, schemas_p / SCHEMA_FILENAMES["calibration_metrics"])

    with tempfile.TemporaryDirectory(prefix="v5_eval_dry_run_") as tmpdir:
        tmp_p = Path(tmpdir)
        final_df.to_csv(tmp_p / "final_metrics.csv", index=False)
        regional_df.to_csv(tmp_p / "regional_metrics.csv", index=False)
        seasonal_df.to_csv(tmp_p / "seasonal_metrics.csv", index=False)
        calibration_df.to_csv(tmp_p / "calibration_metrics.csv", index=False)
        save_reliability_diagram_plot(calibration_df, tmp_p / "reliability_diagram.png", strategy="uniform10")
        files_written = sorted(p.name for p in tmp_p.iterdir())

    return {
        "status": "DRY_RUN_PASSED",
        "synthetic_seed": int(seed),
        "winner_calibrator": winner,
        "cal_comparison": cal_res["cal_comparison"],
        "cal_raw_baseline": cal_res["cal_raw_baseline"],
        "thr_balanced": thr_res["thr_balanced"],
        "thr_high_prec": thr_res["thr_high_prec"],
        "high_prec_achievable_on_val": thr_res["high_prec_achievable"],
        "bootstrap_iterations": int(boot_cfg.get("iterations", 500)),
        "schema_validated_rows": {
            "final_metrics": int(len(final_df)),
            "regional_metrics": int(len(regional_df)),
            "seasonal_metrics": int(len(seasonal_df)),
            "calibration_metrics": int(len(calibration_df)),
        },
        "temp_files_verified": files_written,
        "results_dir_untouched": True,
    }
