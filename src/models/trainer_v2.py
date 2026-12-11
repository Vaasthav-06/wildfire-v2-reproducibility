"""Reusable v2 model definitions, GPU probes, calibration, and statistical metrics.

Why this module is separate from scripts:
Both the main chronological benchmark and the ablation/LOZO/sampling experiments
call these exact functions so every experiment uses identical hyperparameters,
calibration rules, and metric formulas.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.models.evaluation_v2 import block_bootstrap, paired_auc_bootstrap


def detect_gpu_backends() -> dict[str, bool]:
    """Probe CUDA/GPU availability once per run for XGBoost, LightGBM, and CatBoost."""
    status = {"xgboost": False, "lightgbm": False, "catboost": False}
    X_p = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    y_p = np.array([0, 1], dtype=np.int32)

    try:
        XGBClassifier(n_estimators=2, device="cuda", tree_method="hist", verbosity=0).fit(X_p, y_p)
        status["xgboost"] = True
    except Exception as exc:
        logger.warning(f"XGBoost CUDA unavailable ({exc}); falling back to CPU")

    try:
        LGBMClassifier(n_estimators=2, device="gpu", verbose=-1).fit(X_p, y_p)
        status["lightgbm"] = True
    except Exception as exc:
        logger.warning(f"LightGBM GPU unavailable ({exc}); falling back to CPU")

    try:
        CatBoostClassifier(iterations=2, task_type="GPU", verbose=0).fit(X_p, y_p)
        status["catboost"] = True
    except Exception as exc:
        logger.warning(f"CatBoost GPU unavailable ({exc}); falling back to CPU")

    return status


def build_xgb(cfg: dict[str, Any], gpu: bool) -> XGBClassifier:
    """Create a fresh XGBoost classifier using project seed and GPU when available."""
    seed = int(cfg["project"]["random_seed"])
    n_est = int(cfg["training"]["gbdt_n_estimators"])
    return XGBClassifier(
        n_estimators=n_est,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        tree_method="hist",
        device="cuda" if gpu else "cpu",
        random_state=seed,
        n_jobs=-1,
    )


def build_base_candidates(cfg: dict[str, Any], gpu_map: dict[str, bool]) -> dict[str, Any]:
    """Instantiate all five base model families with fixed config hyperparameters."""
    seed = int(cfg["project"]["random_seed"])
    tcfg = cfg["training"]
    n_est = int(tcfg["gbdt_n_estimators"])
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=int(tcfg["rf_n_estimators"]),
            max_depth=int(tcfg["rf_max_depth"]),
            min_samples_leaf=10,
            max_samples=float(tcfg.get("rf_max_samples_frac", 0.45)),
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "XGBoost": build_xgb(cfg, gpu_map.get("xgboost", False)),
        "LightGBM": LGBMClassifier(
            n_estimators=n_est,
            learning_rate=0.1,
            num_leaves=63,
            device="gpu" if gpu_map.get("lightgbm", False) else "cpu",
            random_state=seed,
            verbose=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=n_est,
            learning_rate=0.1,
            depth=6,
            task_type="GPU" if gpu_map.get("catboost", False) else "CPU",
            random_seed=seed,
            verbose=0,
        ),
    }


def positive_proba(model: Any, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Return P(y=1) as float64 regardless of estimator type."""
    probs = model.predict_proba(X)
    if hasattr(model, "classes_"):
        classes = np.asarray(model.classes_)
        pos_idx = int(np.flatnonzero(classes == 1)[0])
        return np.asarray(probs[:, pos_idx], dtype=np.float64)
    return np.asarray(probs[:, 1], dtype=np.float64)


def fit_isotonic_and_thresholds(
    raw_cal_scores: np.ndarray, y_cal: np.ndarray, min_precision: float = 0.85
) -> tuple[IsotonicRegression, float, float]:
    """Fit post-hoc isotonic calibration on Calibration split and pick two thresholds.

    Why two thresholds:
    - balanced_thresh maximizes F1 on calibrated calibration scores.
    - high_prec_thresh hits precision >= min_precision (if achievable) for low-false-alert use.
    """
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(raw_cal_scores, y_cal)
    cal_probs = calibrator.predict(raw_cal_scores)

    precision, recall, thresholds = precision_recall_curve(y_cal, cal_probs)
    p_cut = precision[:-1]
    r_cut = recall[:-1]

    f1_arr = np.divide(
        2.0 * p_cut * r_cut,
        p_cut + r_cut,
        out=np.zeros_like(p_cut),
        where=(p_cut + r_cut) > 0,
    )
    balanced_thresh = float(thresholds[int(np.argmax(f1_arr))]) if len(thresholds) else 0.5

    eligible = np.flatnonzero(p_cut >= min_precision)
    if len(eligible):
        best_idx = eligible[int(np.argmax(r_cut[eligible]))]
        high_prec_thresh = float(thresholds[best_idx])
    else:
        high_prec_thresh = float(thresholds[int(np.argmax(p_cut))]) if len(thresholds) else 0.5

    return calibrator, balanced_thresh, high_prec_thresh


def compute_classification_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float, weights: np.ndarray | None = None
) -> dict[str, Any]:
    """Compute discrimination, calibration, and confusion metrics at one fixed threshold."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    preds = (s >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    out = {
        "n_rows": int(len(y)),
        "positives": int((y == 1).sum()),
        "controls": int((y == 0).sum()),
        "threshold": round(float(threshold), 6),
        "roc_auc": float(roc_auc_score(y, s, sample_weight=weights)),
        "pr_auc_ap": float(average_precision_score(y, s, sample_weight=weights)),
        "brier": float(brier_score_loss(y, s, sample_weight=weights)),
        "accuracy": float(accuracy_score(y, preds, sample_weight=weights)),
        "precision": float(precision_score(y, preds, sample_weight=weights, zero_division=0)),
        "recall": float(recall_score(y, preds, sample_weight=weights, zero_division=0)),
        "f1": float(f1_score(y, preds, sample_weight=weights, zero_division=0)),
        "fpr": fpr,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }
    return out


def compute_calibration_bins(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10, strategy: str = "uniform"
) -> tuple[pd.DataFrame, float]:
    """Build documented reliability bins and Expected Calibration Error (ECE).

    Supporting one explicit protocol (10 uniform bins [0..1] or 10 quantile bins)
    prevents the Figure 3 vs Figure 6 discrepancy noted in R11.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = 0.0
        edges[-1] = 1.0
    else:
        raise ValueError(f"Unsupported binning strategy: {strategy}")

    rows = []
    ece = 0.0
    total = len(y)
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append(
                {
                    "bin": b + 1,
                    "bin_low": lo,
                    "bin_high": hi,
                    "count": 0,
                    "mean_pred": np.nan,
                    "observed_pos_frac": np.nan,
                }
            )
            continue
        mp = float(p[mask].mean())
        of = float(y[mask].mean())
        ece += (cnt / total) * abs(of - mp)
        rows.append(
            {
                "bin": b + 1,
                "bin_low": round(lo, 6),
                "bin_high": round(hi, 6),
                "count": cnt,
                "mean_pred": round(mp, 6),
                "observed_pos_frac": round(of, 6),
            }
        )
    return pd.DataFrame(rows), float(ece)
