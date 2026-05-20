"""
metrics.py
==========
Post-training metric computation using scikit-learn.

Keras tracks accuracy, AUC, precision, and recall online during training.
This module provides richer offline metrics on the held-out test set:
F1-score, confusion matrix, full classification report, and ROC AUC.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """
    Compute a comprehensive set of binary classification metrics.

    Parameters
    ----------
    y_true:
        Ground-truth labels (0 or 1).
    y_pred_proba:
        Model output probabilities for the positive class, shape ``(n,)``
        or ``(n, 1)``.
    threshold:
        Decision threshold for converting probabilities to class predictions.
    class_names:
        Human-readable class names for the classification report.

    Returns
    -------
    dict with keys:
        ``accuracy``, ``precision``, ``recall``, ``f1``, ``roc_auc``,
        ``confusion_matrix``, ``classification_report``.
    """
    if class_names is None:
        class_names = ["Healthy", "Faulty"]

    y_pred_proba = np.asarray(y_pred_proba).ravel()
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = (y_pred_proba >= threshold).astype(int)

    acc   = float(accuracy_score(y_true, y_pred))
    prec  = float(precision_score(y_true, y_pred, zero_division=0))
    rec   = float(recall_score(y_true, y_pred, zero_division=0))
    f1    = float(f1_score(y_true, y_pred, zero_division=0))
    auc   = float(roc_auc_score(y_true, y_pred_proba))
    cm    = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
    )

    metrics = {
        "accuracy":              acc,
        "precision":             prec,
        "recall":                rec,
        "f1":                    f1,
        "roc_auc":               auc,
        "confusion_matrix":      cm,
        "classification_report": report,
        "threshold":             threshold,
    }

    logger.info("─── Test Metrics ─────────────────────────────")
    logger.info("  Accuracy : %.4f", acc)
    logger.info("  Precision: %.4f", prec)
    logger.info("  Recall   : %.4f", rec)
    logger.info("  F1-Score : %.4f", f1)
    logger.info("  ROC-AUC  : %.4f", auc)
    logger.info("Classification Report:\n%s", report)

    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "f1",
    n_steps: int = 100,
) -> tuple[float, float]:
    """
    Search for the probability threshold that maximises *metric* on a sweep.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels.
    y_pred_proba:
        Predicted probabilities for the positive class.
    metric:
        ``'f1'`` or ``'accuracy'``.
    n_steps:
        Number of threshold values to try.

    Returns
    -------
    (best_threshold, best_metric_value)
    """
    thresholds = np.linspace(0.01, 0.99, n_steps)
    scores: list[float] = []

    y_pred_proba = np.asarray(y_pred_proba).ravel()
    y_true = np.asarray(y_true).ravel().astype(int)

    for t in thresholds:
        y_pred = (y_pred_proba >= t).astype(int)
        if metric == "f1":
            scores.append(f1_score(y_true, y_pred, zero_division=0))
        elif metric == "accuracy":
            scores.append(accuracy_score(y_true, y_pred))
        else:
            raise ValueError(f"Unsupported metric: {metric!r}")

    best_idx = int(np.argmax(scores))
    best_t   = float(thresholds[best_idx])
    best_val = float(scores[best_idx])

    logger.info(
        "Optimal threshold (max %s): %.3f → %s = %.4f",
        metric, best_t, metric, best_val,
    )
    return best_t, best_val