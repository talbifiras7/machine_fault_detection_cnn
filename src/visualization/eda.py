"""
eda.py
======
Exploratory Data Analysis pipeline.

Run this script standalone before training to understand the dataset:

    python -m src.visualization.eda

All figures are saved to ``outputs/figures/eda/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data import load_dataset, validate_dataset, check_class_balance
from src.utils.helpers import load_all_configs
from src.utils.logger import get_logger
from src.visualization.plotting import (
    plot_class_distribution,
    plot_correlation_heatmap,
    plot_feature_distributions,
    plot_fft_spectrum,
)

logger = get_logger(__name__)


def run_eda(cfg: dict | None = None, config_dir: str | Path = "configs") -> None:
    """
    Execute the full EDA pipeline and save all figures.

    Parameters
    ----------
    cfg:
        Pre-loaded merged config dict. If None, loads from *config_dir*.
    config_dir:
        Path to the ``configs/`` folder (used when *cfg* is None).
    """
    if cfg is None:
        cfg = load_all_configs(config_dir)

    data_cfg = cfg["data"]
    fig_dir = Path(cfg["training"]["figures_dir"]) / "eda"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    logger.info("=== EDA: Loading dataset ===")
    X, y = load_dataset(
        healthy_path=data_cfg["healthy_csv"],
        faulty_path=data_cfg["faulty_csv"],
        label_col=data_cfg["label_col"],
        feature_start_col=data_cfg["feature_start_col"],
    )

    # ── 2. Validate ───────────────────────────────────────────────────────────
    validate_dataset(X, y, expected_n_features=data_cfg["n_features"])

    # ── 3. Class balance ──────────────────────────────────────────────────────
    logger.info("=== EDA: Class balance ===")
    check_class_balance(y)

    class_names: list[str] = data_cfg["class_names"]

    # ── 4. Figures ────────────────────────────────────────────────────────────
    logger.info("=== EDA: Generating figures ===")

    plot_class_distribution(
        y, class_names=class_names,
        save_path=fig_dir / "class_distribution.png",
    )

    plot_fft_spectrum(
        X, y, class_names=class_names,
        save_path=fig_dir / "fft_spectrum_comparison.png",
    )

    plot_feature_distributions(
        X, y, n_bins_to_plot=6, class_names=class_names,
        save_path=fig_dir / "feature_distributions.png",
    )

    plot_correlation_heatmap(
        X, n_features_to_show=30,
        save_path=fig_dir / "correlation_heatmap.png",
    )

    # ── 5. Basic statistics ───────────────────────────────────────────────────
    logger.info("=== EDA: Summary statistics ===")
    logger.info("X — min: %.4f | max: %.4f | mean: %.4f | std: %.4f",
                X.min(), X.max(), X.mean(), X.std())

    for lbl, name in enumerate(class_names):
        subset = X[y == lbl]
        logger.info(
            "  %s — samples: %d | mean: %.4f | std: %.4f | max: %.4f",
            name, len(subset), subset.mean(), subset.std(), subset.max(),
        )

    logger.info("EDA complete. Figures saved to: %s", fig_dir)


if __name__ == "__main__":
    run_eda()