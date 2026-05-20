"""
plotting.py
===========
Low-level plotting helpers used by both the EDA script and the
evaluation pipeline.

All functions accept a ``save_path`` argument; when provided, the figure
is saved to disk and closed (no GUI shown).  This keeps the pipeline
headless-server-friendly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Consistent style across all figures
plt.rcParams.update({
    "figure.dpi":     150,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "font.size":      11,
})
PALETTE = ["#2196F3", "#F44336"]   # blue = healthy, red = faulty


def _save_or_show(fig: plt.Figure, save_path: str | Path | None) -> None:
    """Save and close figure, or show interactively."""
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("Figure saved → %s", save_path)
    else:
        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Class distribution
# ─────────────────────────────────────────────────────────────────────────────

def plot_class_distribution(
    y: np.ndarray,
    class_names: list[str] | None = None,
    title: str = "Class Distribution",
    save_path: str | Path | None = None,
) -> None:
    """Bar chart of per-class sample counts."""
    class_names = class_names or ["Healthy", "Faulty"]
    labels, counts = np.unique(y, return_counts=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(
        [class_names[int(l)] for l in labels],
        counts,
        color=PALETTE,
        edgecolor="white",
        linewidth=0.8,
    )
    ax.bar_label(bars, fmt="%d", padding=4)
    ax.set_title(title)
    ax.set_ylabel("Sample count")
    ax.set_ylim(0, counts.max() * 1.15)
    _save_or_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────────────
# FFT spectrum
# ─────────────────────────────────────────────────────────────────────────────

def plot_fft_spectrum(
    X: np.ndarray,
    y: np.ndarray,
    n_samples: int = 5,
    class_names: list[str] | None = None,
    title: str = "Mean FFT Spectrum",
    save_path: str | Path | None = None,
) -> None:
    """
    Overlay mean FFT spectrum for each class.

    Parameters
    ----------
    X:
        Feature matrix ``(n_samples, n_features)``.
    y:
        Binary labels.
    n_samples:
        Number of individual sample traces to plot (for context).
    """
    class_names = class_names or ["Healthy", "Faulty"]
    freq_idx = np.arange(X.shape[1])

    fig, ax = plt.subplots(figsize=(10, 4))
    for lbl, name, colour in zip([0, 1], class_names, PALETTE):
        mask = y == lbl
        subset = X[mask]
        mean_spec = subset.mean(axis=0)
        std_spec  = subset.std(axis=0)

        ax.plot(freq_idx, mean_spec, label=f"{name} (mean)", color=colour, lw=1.5)
        ax.fill_between(
            freq_idx,
            mean_spec - std_spec,
            mean_spec + std_spec,
            color=colour, alpha=0.15,
        )

    ax.set_title(title)
    ax.set_xlabel("FFT Bin Index")
    ax.set_ylabel("Magnitude")
    ax.legend()
    _save_or_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Feature distribution
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_distributions(
    X: np.ndarray,
    y: np.ndarray,
    n_bins_to_plot: int = 6,
    class_names: list[str] | None = None,
    save_path: str | Path | None = None,
) -> None:
    """Histogram grid for a selection of FFT bins, coloured by class."""
    class_names = class_names or ["Healthy", "Faulty"]
    n_features = X.shape[1]
    # Evenly spaced feature indices
    indices = np.linspace(0, n_features - 1, n_bins_to_plot, dtype=int)

    cols = 3
    rows = int(np.ceil(n_bins_to_plot / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 3))
    axes = axes.ravel()

    for ax, idx in zip(axes, indices):
        for lbl, name, colour in zip([0, 1], class_names, PALETTE):
            ax.hist(
                X[y == lbl, idx],
                bins=40, alpha=0.6, color=colour, label=name, density=True,
            )
        ax.set_title(f"Bin {idx}")
        ax.set_xlabel("Magnitude")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    # Hide unused axes
    for ax in axes[n_bins_to_plot:]:
        ax.set_visible(False)

    fig.suptitle("FFT Bin Feature Distributions", y=1.01)
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Correlation heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_correlation_heatmap(
    X: np.ndarray,
    n_features_to_show: int = 30,
    title: str = "Feature Correlation (first N bins)",
    save_path: str | Path | None = None,
) -> None:
    """Seaborn heatmap of feature–feature Pearson correlations."""
    subset = X[:, :n_features_to_show]
    corr = np.corrcoef(subset.T)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title)
    ax.set_xlabel("FFT Bin Index")
    ax.set_ylabel("FFT Bin Index")
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Training curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(
    history: dict[str, list[float]],
    metrics: list[str] | None = None,
    save_path: str | Path | None = None,
) -> None:
    """
    Plot train/val curves for each metric in *history*.

    Parameters
    ----------
    history:
        ``model.history.history`` dict (or equivalent loaded from JSON).
    metrics:
        Metrics to plot (default: loss, accuracy, auc).
    """
    if metrics is None:
        metrics = [m for m in ("loss", "accuracy", "auc") if m in history]

    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        ax.plot(history[metric], label="Train", color="#2196F3")
        val_key = f"val_{metric}"
        if val_key in history:
            ax.plot(history[val_key], label="Val", color="#F44336", linestyle="--")
        ax.set_title(metric.replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.legend()

    fig.suptitle("Training History", y=1.02)
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Confusion matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray | list,
    class_names: list[str] | None = None,
    normalise: bool = True,
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
) -> None:
    """
    Heatmap of a confusion matrix.

    Parameters
    ----------
    cm:
        2×2 confusion matrix (counts).
    normalise:
        If True, show row-normalised fractions alongside counts.
    """
    class_names = class_names or ["Healthy", "Faulty"]
    cm = np.asarray(cm)

    fig, ax = plt.subplots(figsize=(5, 4))
    if normalise:
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        annot = np.array(
            [[f"{cm_norm[i,j]:.2f}\n({cm[i,j]})" for j in range(2)] for i in range(2)]
        )
        data = cm_norm
    else:
        annot = cm.astype(str)
        data  = cm

    sns.heatmap(
        data,
        ax=ax,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        cbar=False,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────────────
# ROC curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc: float,
    title: str = "ROC Curve",
    save_path: str | Path | None = None,
) -> None:
    """Plot Receiver Operating Characteristic curve."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color="#2196F3", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Precision-Recall curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_pr_curve(
    precision: np.ndarray,
    recall: np.ndarray,
    avg_precision: float,
    title: str = "Precision-Recall Curve",
    save_path: str | Path | None = None,
) -> None:
    """Plot Precision-Recall curve."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.step(recall, precision, color="#F44336", lw=2,
            label=f"AP = {avg_precision:.4f}", where="post")
    ax.set_xlim([0.0, 1.01])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    _save_or_show(fig, save_path)