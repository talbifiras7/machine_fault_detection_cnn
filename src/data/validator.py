"""
validator.py
============
Dataset integrity checks run immediately after loading raw data.

Raises ``ValueError`` on any critical failure so the pipeline fails fast
rather than silently producing bad models.
"""

from __future__ import annotations

import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when a dataset fails a validation check."""


def validate_dataset(
    X: np.ndarray,
    y: np.ndarray,
    expected_n_features: int = 1024,
    expected_labels: tuple[int, ...] = (0, 1),
    max_nan_fraction: float = 0.0,
    min_samples_per_class: int = 50,
) -> None:
    """
    Run a suite of sanity checks on ``(X, y)`` arrays.

    Parameters
    ----------
    X:
        Feature matrix of shape ``(n_samples, n_features)``.
    y:
        Label vector of shape ``(n_samples,)``.
    expected_n_features:
        Expected number of FFT bins.
    expected_labels:
        Expected unique label values (default binary: 0 and 1).
    max_nan_fraction:
        Maximum allowed fraction of NaN values (default 0 — none allowed).
    min_samples_per_class:
        Minimum number of samples required per class.

    Raises
    ------
    DataValidationError
        On any failed check.
    """
    logger.info("Running dataset validation …")

    # ── Shape checks ──────────────────────────────────────────────────────────
    if X.ndim != 2:
        raise DataValidationError(f"X must be 2-D, got shape {X.shape}")
    if y.ndim != 1:
        raise DataValidationError(f"y must be 1-D, got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise DataValidationError(
            f"X and y row mismatch: {X.shape[0]} vs {y.shape[0]}"
        )

    n_samples, n_features = X.shape
    logger.info("  Samples: %d | Features: %d", n_samples, n_features)

    if n_features != expected_n_features:
        raise DataValidationError(
            f"Expected {expected_n_features} features, got {n_features}"
        )

    # ── Label checks ──────────────────────────────────────────────────────────
    found_labels = set(np.unique(y).tolist())
    missing = set(expected_labels) - found_labels
    extra = found_labels - set(expected_labels)
    if missing:
        raise DataValidationError(f"Missing expected labels: {missing}")
    if extra:
        logger.warning("Unexpected labels found (ignored): %s", extra)

    for lbl in expected_labels:
        count = int((y == lbl).sum())
        logger.info("  Class %d count: %d", lbl, count)
        if count < min_samples_per_class:
            raise DataValidationError(
                f"Class {lbl} has only {count} samples "
                f"(min required: {min_samples_per_class})"
            )

    # ── NaN / Inf checks ──────────────────────────────────────────────────────
    nan_count = int(np.isnan(X).sum())
    inf_count = int(np.isinf(X).sum())
    nan_frac = nan_count / X.size

    if nan_frac > max_nan_fraction:
        raise DataValidationError(
            f"NaN fraction {nan_frac:.4f} exceeds threshold {max_nan_fraction}"
        )
    if inf_count > 0:
        raise DataValidationError(f"Found {inf_count} Inf values in X")

    logger.info("  NaN count: %d | Inf count: %d — OK", nan_count, inf_count)

    # ── Value range ───────────────────────────────────────────────────────────
    x_min, x_max = float(X.min()), float(X.max())
    logger.info("  Feature range: [%.4f, %.4f]", x_min, x_max)
    if x_min < 0:
        logger.warning(
            "Negative feature values detected (min=%.4f). "
            "FFT magnitudes should be non-negative.",
            x_min,
        )

    logger.info("Dataset validation PASSED ✓")


def check_class_balance(y: np.ndarray) -> dict[int, float]:
    """
    Compute and log per-class fraction.

    Returns
    -------
    dict mapping label → fraction in [0, 1].
    """
    total = len(y)
    balance: dict[int, float] = {}
    for lbl in np.unique(y):
        frac = float((y == lbl).sum()) / total
        balance[int(lbl)] = frac
        logger.info("  Class %d: %.1f%%", lbl, frac * 100)

    imbalance_ratio = max(balance.values()) / min(balance.values())
    if imbalance_ratio > 1.5:
        logger.warning(
            "Class imbalance detected (ratio %.2f). "
            "Consider imbalance_strategy in data_config.yaml.",
            imbalance_ratio,
        )
    return balance