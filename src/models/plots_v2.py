"""Publication-quality v2 charts (300-dpi PNG + vector PDF, readable typography).

Addresses these evaluation points:
- N05: larger axes, legends, and panel labels + vector PDF export.
- R11: single documented calibration protocol (10 uniform bins) & monthly supports.
- R12: separate signed meta-learner coefficients from mean |SHAP| attributions,
       and use neutral non-causal titles/annotations.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve


plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "figure.titlesize": 13.5,
    }
)


def _save_both(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison_bars(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot ROC-AUC, PR-AUC (AP), and F1 across all benchmarked models."""
    df = summary_df.sort_values("roc_auc", ascending=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True)
    metrics = [("roc_auc", "ROC-AUC"), ("pr_auc_ap", "PR-AUC (Average Precision)"), ("f1", "F1 Score")]
    colors = ["#4C9BE8" if not str(m).startswith("Forward") else "#2ECC71" for m in df["model"]]

    for ax, (col, title) in zip(axes, metrics):
        bars = ax.barh(df["model"], df[col], color=colors, edgecolor="#1E293B", linewidth=0.6)
        ax.set_title(title)
        ax.set_xlim(max(0.0, float(df[col].min()) - 0.08), min(1.02, float(df[col].max()) + 0.04))
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, df[col]):
            ax.text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)

    fig.suptitle("Untouched 2024–2025 Holdout Benchmark (Chronological Split)", y=1.02)
    fig.tight_layout()
    _save_both(fig, out_dir / "fig_model_comparison")


def plot_roc_pr_and_confusion(
    y_true: np.ndarray,
    curves_by_model: dict[str, np.ndarray],
    cm_counts: dict[str, int],
    model_label: str,
    threshold: float,
    out_dir: Path,
) -> None:
    """3-panel diagnostic figure: ROC curves, PR curves, and principal confusion matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel (a): ROC
    ax = axes[0]
    for name, probs in curves_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        ax.plot(fpr, tpr, linewidth=1.8, label=name)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6)
    ax.set_title("(a) ROC Curves (2024–2025 Holdout)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.3)

    # Panel (b): PR
    ax = axes[1]
    for name, probs in curves_by_model.items():
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ax.plot(rec, prec, linewidth=1.8, label=name)
    ax.axhline(float(np.mean(y_true)), color="k", linestyle="--", linewidth=1, alpha=0.6, label="Sampled prevalence (0.50)")
    ax.set_title("(b) Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left", frameon=True)
    ax.grid(alpha=0.3)

    # Panel (c): Confusion Matrix
    ax = axes[2]
    cm = np.array([[cm_counts["tn"], cm_counts["fp"]], [cm_counts["fn"], cm_counts["tp"]]])
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: Control (0)", "Pred: Fire (1)"],
        yticklabels=["True: Control (0)", "True: Fire (1)"],
        annot_kws={"size": 11},
        ax=ax,
    )
    ax.set_title(f"(c) {model_label}\n(Threshold = {threshold:.4f})")

    fig.tight_layout()
    _save_both(fig, out_dir / "fig_roc_pr_confusion")


def plot_calibration_single_protocol(
    bins_raw_df: pd.DataFrame,
    bins_cal_df: pd.DataFrame,
    ece_raw: float,
    ece_cal: float,
    all_models_bins: dict[str, tuple[pd.DataFrame, float]],
    model_name: str,
    out_dir: Path,
) -> None:
    """Plot before/after isotonic calibration and all-model reliability under one 10-bin protocol."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Panel (a): Before vs After calibration for principal model
    ax = axes[0]
    r_valid = bins_raw_df.dropna(subset=["mean_pred", "observed_pos_frac"])
    c_valid = bins_cal_df.dropna(subset=["mean_pred", "observed_pos_frac"])
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect reliability")
    ax.plot(r_valid["mean_pred"], r_valid["observed_pos_frac"], "o-", linewidth=2, label=f"Uncalibrated (ECE={ece_raw:.4f})")
    ax.plot(c_valid["mean_pred"], c_valid["observed_pos_frac"], "s-", linewidth=2, label=f"Isotonic calibrated (ECE={ece_cal:.4f})")
    ax.set_title(f"(a) {model_name}: Calibration Before vs. After")
    ax.set_xlabel("Mean Predicted Score (10 Uniform Bins)")
    ax.set_ylabel("Observed Positive Fraction (Sampled 1:1)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    # Panel (b): All calibrated models using exact same 10 uniform bins
    ax = axes[1]
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect reliability")
    for mname, (bdf, ece) in all_models_bins.items():
        v = bdf.dropna(subset=["mean_pred", "observed_pos_frac"])
        ax.plot(v["mean_pred"], v["observed_pos_frac"], "o-", linewidth=1.6, markersize=5, label=f"{mname} (ECE={ece:.4f})")
    ax.set_title("(b) Calibrated Reliability Comparison (10 Uniform Bins)")
    ax.set_xlabel("Mean Predicted Score")
    ax.set_ylabel("Observed Positive Fraction (Sampled 1:1)")
    ax.legend(loc="upper left", fontsize=8.8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    _save_both(fig, out_dir / "fig_calibration_reliability")


def plot_monthly_diagnostics(monthly_df: pd.DataFrame, model_name: str, out_dir: Path) -> None:
    """Plot monthly test ROC-AUC, PR-AUC, and exact 1:1 class support (R04, R11)."""
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})

    x = np.arange(len(monthly_df))
    ax = axes[0]
    ax.plot(x, monthly_df["roc_auc"], "o-", linewidth=2, label="ROC-AUC")
    ax.plot(x, monthly_df["pr_auc_ap"], "s-", linewidth=2, label="PR-AUC (AP)")
    ax.plot(x, monthly_df["recall"], "^--", linewidth=1.6, label="Recall")
    ax.set_ylabel("Score")
    ax.set_ylim(0.5, 1.02)
    ax.set_title(f"{model_name} Monthly Performance on 2024–2025 Holdout (1:1 Date-Matched)")
    ax.legend(loc="lower left", ncol=3)
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.bar(x - 0.18, monthly_df["positives"], width=0.36, label="Positives (Fire)", color="#E74C3C")
    ax2.bar(x + 0.18, monthly_df["controls"], width=0.36, label="Controls (Non-detection)", color="#3498DB")
    ax2.set_ylabel("Row Count")
    ax2.set_xlabel("Test Month")
    ax2.set_xticks(x)
    ax2.set_xticklabels(monthly_df["month"], rotation=45, ha="right")
    ax2.legend(loc="upper right")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    _save_both(fig, out_dir / "fig_monthly_diagnostics")


def plot_lozo_comparison(lozo_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot matched-budget LOZO spatial transfer vs temporal baseline (R10, N05)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    zones = lozo_df["zone"].str.replace("_", " ")
    x = np.arange(len(zones))
    w = 0.36

    ax = axes[0]
    ax.bar(x - w / 2, lozo_df["temporal_baseline_auc"], width=w, label="Temporal Split (500k cap)", color="#4C9BE8")
    ax.bar(x + w / 2, lozo_df["lozo_roc_auc"], width=w, label="LOZO Spatial Holdout (500k cap)", color="#F4845F")
    ax.set_xticks(x)
    ax.set_xticklabels(zones, rotation=30, ha="right")
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("(a) Matched-Budget Spatial vs. Temporal ROC-AUC")
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    ax2.bar(x - w / 2, lozo_df["lozo_precision"], width=w, label="LOZO Precision", color="#2ECC71")
    ax2.bar(x + w / 2, lozo_df["lozo_recall"], width=w, label="LOZO Recall", color="#9B59B6")
    ax2.plot(x, lozo_df["lozo_fpr"], "ko--", linewidth=1.6, label="False Positive Rate")
    ax2.set_xticks(x)
    ax2.set_xticklabels(zones, rotation=30, ha="right")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Rate")
    ax2.set_title("(b) LOZO Precision, Recall, and False Positive Rate")
    ax2.legend(loc="lower left")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    _save_both(fig, out_dir / "fig_lozo_spatial_cv")


def plot_sampling_comparison(monthly_samp_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot DCNS vs Random-Uniform monthly recall across 2024-2025 (R08)."""
    fig, ax = plt.subplots(figsize=(13, 4.8))
    x = np.arange(len(monthly_samp_df))
    ax.plot(x, monthly_samp_df["dcns_recall"], "o-", linewidth=2, label="Date-Conditional Negative Sampling (DCNS)")
    ax.plot(x, monthly_samp_df["ru_recall"], "s--", linewidth=2, label="Random-Uniform Sampling (RU)")
    ax.set_xticks(x)
    ax.set_xticklabels(monthly_samp_df["month"], rotation=45, ha="right")
    ax.set_ylim(0.0, 1.03)
    ax.set_ylabel("Monthly Recall (Untouched 2024–2025 Holdout)")
    ax.set_xlabel("Test Month")
    ax.set_title("Monthly Recall: DCNS vs. Random-Uniform Training Controls (XGBoost)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.16), framealpha=0.95)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_both(fig, out_dir / "fig_sampling_comparison")


def plot_ablation_results(ablation_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot coupled perturbation ΔAUC vs retrained removal ΔAUC side by side (R08, R05)."""
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    y = np.arange(len(ablation_df))
    h = 0.36
    ax.barh(y - h / 2, ablation_df["perturbation_delta_auc"], height=h, label="Coupled Perturbation ΔAUC", color="#F39C12")
    ax.barh(y + h / 2, ablation_df["retrained_delta_auc"], height=h, label="Retrained Removal ΔAUC", color="#C0392B")
    ax.axvline(0.0, color="black", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(ablation_df["group"])
    ax.set_xlabel("Change in Test ROC-AUC vs. Principal 9-Feature Model")
    ax.set_title("Feature-Group Sensitivity: Coupled Perturbation vs. Retrained Removal")
    ax.legend(loc="lower left")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save_both(fig, out_dir / "fig_ablation_comparison")


def plot_shap_and_meta(
    meta_coef_df: pd.DataFrame,
    meta_shap_df: pd.DataFrame,
    feat_shap_df: pd.DataFrame,
    vpd_vals: np.ndarray,
    vpd_shap: np.ndarray,
    evi_vals: np.ndarray,
    out_dir: Path,
) -> None:
    """Plot properly labeled meta-learner coefficients, meta SHAP, feature SHAP, and VPD dependence (R12)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))

    # Panel (a): Signed logistic meta-learner coefficients
    ax = axes[0, 0]
    c_df = meta_coef_df.sort_values("coefficient")
    ax.barh(c_df["base_model"], c_df["coefficient"], color="#3498DB")
    ax.axvline(0.0, color="black", linewidth=1)
    ax.set_title("(a) Stacking Meta-Learner Coefficients (Log-Odds Scale)")
    ax.set_xlabel("Logistic Regression Coefficient")
    ax.grid(axis="x", alpha=0.3)

    # Panel (b): Mean |SHAP| of base-learner inputs (NOT coefficients!)
    ax = axes[0, 1]
    s_df = meta_shap_df.sort_values("mean_abs_shap")
    ax.barh(s_df["base_model"], s_df["mean_abs_shap"], color="#2ECC71")
    ax.set_title("(b) Meta-Learner Input Attribution (Mean |SHAP|)")
    ax.set_xlabel("Mean |SHAP Value| (Base Probability Inputs)")
    ax.grid(axis="x", alpha=0.3)

    # Panel (c): Top 12 features by mean |SHAP| (XGBoost TreeExplainer)
    ax = axes[1, 0]
    top = feat_shap_df.head(12).iloc[::-1]
    ax.barh(top["feature"], top["mean_abs_shap"], color="#8E44AD")
    ax.set_title("(c) Top 12 Features by Mean |SHAP| (XGBoost, N=2,000)")
    ax.set_xlabel("Mean |SHAP Value| (Log-Odds Scale)")
    ax.grid(axis="x", alpha=0.3)

    # Panel (d): VPD SHAP dependence colored by EVI (neutral wording, R12)
    ax = axes[1, 1]
    sc = ax.scatter(vpd_vals, vpd_shap, c=evi_vals, cmap="YlGn", s=14, alpha=0.75)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Prior-Month EVI")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_title("(d) VPD SHAP Attribution Colored by EVI (Non-Causal)")
    ax.set_xlabel("Vapor Pressure Deficit (kPa)")
    ax.set_ylabel("SHAP Value for VPD (Log-Odds)")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    _save_both(fig, out_dir / "fig_shap_diagnostics")
