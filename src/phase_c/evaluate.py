"""ROC, AUC, calibration evaluation for Phase C."""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score


def bootstrap_auc_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, alpha: float = 0.05) -> Tuple[float, float]:
    """Bootstrap 95% CI for AUC (stratified by class)."""
    aucs = []
    rng = np.random.default_rng(42)
    for _ in range(n_boot):
        idx = rng.choice(len(y_true), size=len(y_true), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_pred[idx]))
    aucs = np.array(aucs)
    lo, hi = np.percentile(aucs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def compute_ece(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_pred >= bin_edges[i]) & (y_pred < bin_edges[i + 1])
        if mask.sum() > 0:
            mean_pred = y_pred[mask].mean()
            mean_obs = y_true[mask].mean()
            ece += mask.sum() * np.abs(mean_pred - mean_obs)
    return ece / len(y_true)


def reliability_diagram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
    ax=None,
    title: str = "",
) -> plt.Axes:
    """Plot reliability diagram (calibration curve)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    mean_obs = []
    mean_pred = []
    for i in range(n_bins):
        mask = (y_pred >= bin_edges[i]) & (y_pred < bin_edges[i + 1])
        if mask.sum() > 0:
            mean_obs.append(y_true[mask].mean())
            mean_pred.append(y_pred[mask].mean())
        else:
            mean_obs.append(np.nan)
            mean_pred.append(bin_centers[i])
    mean_obs = np.array(mean_obs)
    mean_pred = np.array(mean_pred)
    valid = ~np.isnan(mean_obs)
    if valid.any():
        ax.bar(bin_centers[valid] - 0.02, mean_obs[valid], width=0.04, alpha=0.7, label="Observed")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Mean observed default rate")
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def plot_roc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str = "",
    ax=None,
) -> Tuple[plt.Axes, float]:
    """Plot ROC curve; return ax and AUC."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax, auc


def evaluate_all(
    results: Dict[str, Dict],
    out_dir: Path,
) -> Dict:
    """
    results: {split: {model_name: {"y_true": arr, "y_pred": arr}}}
    """
    import pandas as pd
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)

    rows = []
    for split, models in results.items():
        model_list = list(models.keys())
        n_models = len(model_list)
        # ROC: all models on one plot
        fig, ax = plt.subplots(figsize=(6, 6))
        for model_name, data in models.items():
            y_true = data["y_true"]
            y_pred = data["y_pred"]
            auc = roc_auc_score(y_true, y_pred)
            ece = compute_ece(y_true, y_pred)
            auc_lo, auc_hi = bootstrap_auc_ci(y_true, y_pred)
            rows.append({"split": split, "model": model_name, "AUC": auc, "AUC_lo": auc_lo, "AUC_hi": auc_hi, "ECE": ece})
            plot_roc(y_true, y_pred, label=model_name, ax=ax)
        ax.set_title(f"ROC curves - {split}")
        fig.tight_layout()
        fig.savefig(out_dir / "figures" / f"roc_combined_{split}.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Calibration: one subplot per model
        ncol = min(3, n_models)
        nrow = (n_models + ncol - 1) // ncol
        fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 5 * nrow))
        axes = np.atleast_2d(axes)
        for idx, model_name in enumerate(model_list):
            r, c = idx // ncol, idx % ncol
            reliability_diagram(models[model_name]["y_true"], models[model_name]["y_pred"],
                                ax=axes[r, c], title=model_name)
        for idx in range(n_models, nrow * ncol):
            r, c = idx // ncol, idx % ncol
            axes[r, c].set_visible(False)
        fig.suptitle(f"Calibration - {split}")
        fig.tight_layout()
        fig.savefig(out_dir / "figures" / f"calibration_{split}.png", dpi=150, bbox_inches="tight")
        plt.close()

    tbl = pd.DataFrame(rows)
    tbl.to_csv(out_dir / "tables" / "evaluation_results.csv", index=False)
    return {"rows": rows, "table": tbl}
