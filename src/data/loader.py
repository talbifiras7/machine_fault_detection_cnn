"""
loader.py
=========
Raw CSV ingestion for the vibration FFT fault-detection dataset.

The raw data layout (confirmed from dataset inspection):
    col 0        — sample index        (dropped)
    col 1        — label               (0 = healthy, 1 = faulty)
    col 2 … 1025 — 1 024 FFT magnitude bins

This module loads both CSVs, attaches labels, concatenates them into a
single DataFrame, and returns (X, y) NumPy arrays ready for preprocessing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_single_csv(
    path: str | Path,
    label_col: int = 1,
    feature_start_col: int = 2,
    on_bad_lines: str = "skip",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load one CSV file and return (features, labels).

    Parameters
    ----------
    path:
        Path to the CSV file.
    label_col:
        Zero-based column index of the label column.
    feature_start_col:
        Zero-based column index where feature columns begin.
    on_bad_lines:
        pandas ``on_bad_lines`` strategy — ``'skip'`` drops malformed rows.

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray, shape (n_samples,)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    logger.info("Loading CSV: %s", path)
    df = pd.read_csv(path, header=None, on_bad_lines=on_bad_lines)
    logger.info("  Raw shape: %s", df.shape)

    y = df.iloc[:, label_col].values.astype(np.int32)
    X = df.iloc[:, feature_start_col:].values.astype(np.float32)

    logger.info("  Features shape: %s | Labels unique: %s", X.shape, np.unique(y))
    return X, y


def load_dataset(
    healthy_path: str | Path,
    faulty_path: str | Path,
    label_col: int = 1,
    feature_start_col: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load and concatenate healthy + faulty CSVs.

    Parameters
    ----------
    healthy_path:
        Path to ``healthy.csv``.
    faulty_path:
        Path to ``faulty.csv``.
    label_col:
        Zero-based column index of the label (same in both files).
    feature_start_col:
        Zero-based column index where FFT features start.

    Returns
    -------
    X : np.ndarray, shape (n_total, n_features)
        All FFT feature vectors.
    y : np.ndarray, shape (n_total,)
        Binary labels (0 = healthy, 1 = faulty).
    """
    X_h, y_h = load_single_csv(healthy_path, label_col, feature_start_col)
    X_f, y_f = load_single_csv(faulty_path, label_col, feature_start_col)

    X = np.concatenate([X_h, X_f], axis=0)
    y = np.concatenate([y_h, y_f], axis=0)

    logger.info(
        "Dataset assembled — total samples: %d | features: %d | "
        "healthy: %d | faulty: %d",
        len(X), X.shape[1], int((y == 0).sum()), int((y == 1).sum()),
    )
    return X, y