"""
evaluate.py
===========
Full model evaluation on the held-out test set.

Produces:
  - Classification metrics (accuracy, precision, recall, F1, ROC-AUC)
  - Confusion matrix figure
  - ROC curve figure
  - Precision-Recall curve figure
  - Misclassification analysis
  - Saved JSON metrics

Usage::

    python -m src.evaluation.evaluate
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)
from tensorflow import keras

from src.training.metrics import compute_binary_metrics, find_optimal_threshold
from src.utils.helpers import load_all_configs, save_json
from src.utils.logger import get_logger
from src.visualization.plotting import (
    plot_confusion_matrix,
    plot_pr_curve,
    plot_roc_curve,
)

logger = get_logger(__name__)


def evaluate_model(
    model: keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str] | None = None,
    figures_dir: str | Path = "outputs/figures",
    metrics_dir: str | Path = "outputs/metrics",
    threshold: float = 0.5,
    find_best_threshold: bool = True,
) -> dict[str, Any]:
    """
    Evaluate a trained model on the test set and save all artefacts.

    Parameters
    ----------
    model:
        Trained Keras model (binary classifier).
    X_test:
        Test feature matrix ``(n_samples, n_features)``.
    y_test:
        Test labels ``(n_samples,)``.
    class_names:
        Human-readable class names.
    figures_dir:
        Directory for evaluation figures.
    metrics_dir:
        Directory for JSON metrics.
    threshold:
        Default decision threshold.
    find_best_threshold:
        Sweep thresholds to find the best F1 threshold.

    Returns
    -------
    dict of all computed metrics.
    """
    if class_names is None:
        class_names = ["Healthy", "Faulty"]

    figures_dir = Path(figures_dir) / "evaluation"
    metrics_dir = Path(metrics_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Predict ────────────────────────────────────────────────────────────
    logger.info("Running model inference on test set (%d samples) …", len(X_test))
    # Expand channel dim: (n, 1024) → (n, 1024, 1)
    X_expanded = X_test[:, :, np.newaxis].astype(np.float32)
    y_proba = model.predict(X_expanded, verbose=0).ravel()

    # ── 2. Optional: optimal threshold ───────────────────────────────────────
    if find_best_threshold:
        threshold, _ = find_optimal_threshold(y_test, y_proba, metric="f1")

    # ── 3. Core metrics ───────────────────────────────────────────────────────
    metrics = compute_binary_metrics(
        y_test, y_proba, threshold=threshold, class_names=class_names
    )

    # ── 4. ROC curve ──────────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plot_roc_curve(
        fpr, tpr, auc=metrics["roc_auc"],
        save_path=figures_dir / "roc_curve.png",
    )

    # ── 5. Precision-Recall curve ─────────────────────────────────────────────
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, y_proba)
    avg_prec = float(average_precision_score(y_test, y_proba))
    plot_pr_curve(
        prec_arr, rec_arr, avg_precision=avg_prec,
        save_path=figures_dir / "precision_recall_curve.png",
    )

    # ── 6. Confusion matrix ───────────────────────────────────────────────────
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=class_names,
        save_path=figures_dir / "confusion_matrix.png",
    )

    # ── 7. Misclassification analysis ─────────────────────────────────────────
    misclassified = _analyse_misclassifications(X_test, y_test, y_proba, threshold)
    metrics["misclassification_analysis"] = misclassified

    # ── 8. Save metrics JSON ──────────────────────────────────────────────────
    save_json(metrics, metrics_dir / "test_metrics.json")

    logger.info("Evaluation complete. Results saved to: %s", metrics_dir)
    return metrics


def _analyse_misclassifications(
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """
    Identify misclassified samples and compute basic statistics.

    Returns
    -------
    dict with FP/FN counts and high-confidence error statistics.
    """
    y_pred = (y_proba >= threshold).astype(int)
    y_test  = y_test.astype(int)

    fp_mask = (y_pred == 1) & (y_test == 0)  # false positives
    fn_mask = (y_pred == 0) & (y_test == 1)  # false negatives

    report = {
        "total_misclassified":  int((y_pred != y_test).sum()),
        "false_positives":      int(fp_mask.sum()),
        "false_negatives":      int(fn_mask.sum()),
        "fp_mean_proba":        float(y_proba[fp_mask].mean()) if fp_mask.any() else None,
        "fn_mean_proba":        float(y_proba[fn_mask].mean()) if fn_mask.any() else None,
    }

    logger.info(
        "Misclassifications — FP: %d | FN: %d | Total: %d",
        report["false_positives"],
        report["false_negatives"],
        report["total_misclassified"],
    )
    return report


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    from src.data import load_dataset, validate_dataset
    from src.preprocessing import preprocess_pipeline, load_scaler
    from src.preprocessing.preprocess import apply_scaler

    cfg = load_all_configs()
    data_cfg = cfg["data"]
    tr_cfg   = cfg["training"]

    # Load data
    X, y = load_dataset(
        healthy_path=data_cfg["healthy_csv"],
        faulty_path=data_cfg["faulty_csv"],
    )
    validate_dataset(X, y)

    # Preprocess (load saved scaler)
    from src.preprocessing.preprocess import split_dataset, impute_missing
    X = impute_missing(X)
    _, _, X_test, _, _, y_test = split_dataset(X, y, random_seed=data_cfg["random_seed"])
    scaler  = load_scaler(data_cfg["scaler_path"])
    X_test  = apply_scaler(X_test, scaler)

    # Load best model
    model_path = Path(tr_cfg["models_dir"]) / tr_cfg["best_model_name"]
    model = keras.models.load_model(str(model_path))

    evaluate_model(
        model, X_test, y_test,
        class_names=data_cfg["class_names"],
        figures_dir=tr_cfg["figures_dir"],
        metrics_dir=tr_cfg["metrics_dir"],
    )


if __name__ == "__main__":
    main()