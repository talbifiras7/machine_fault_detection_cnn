"""
inference.py
============
Single-sample and batch inference helpers.

Used both during model evaluation and at deployment time to time the
inference pipeline end-to-end.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from tensorflow import keras

from src.preprocessing.preprocess import load_scaler, apply_scaler
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FaultDetectorInference:
    """
    Wraps the trained Keras model for production-style inference.

    Parameters
    ----------
    model_path:
        Path to the saved ``.keras`` model file.
    scaler_path:
        Path to the persisted scaler pickle.
    threshold:
        Decision boundary for binary prediction (default 0.5).
    """

    def __init__(
        self,
        model_path: str | Path,
        scaler_path: str | Path,
        threshold: float = 0.5,
    ) -> None:
        self.model = keras.models.load_model(str(model_path))
        self.scaler = load_scaler(scaler_path)
        self.threshold = threshold
        logger.info("Inference engine loaded. Model: %s", model_path)

    # ─────────────────────────────────────────────────────────────────────────

    def preprocess(self, X_raw: np.ndarray) -> np.ndarray:
        """
        Apply scaler and add channel dimension.

        Parameters
        ----------
        X_raw:
            Raw FFT feature matrix ``(n_samples, n_features)`` or
            single vector ``(n_features,)``.

        Returns
        -------
        np.ndarray of shape ``(n_samples, n_features, 1)``.
        """
        if X_raw.ndim == 1:
            X_raw = X_raw[np.newaxis, :]
        X_scaled = apply_scaler(X_raw, self.scaler)
        return X_scaled[:, :, np.newaxis]

    def predict_proba(self, X_raw: np.ndarray) -> np.ndarray:
        """
        Return positive-class probabilities.

        Returns
        -------
        np.ndarray of shape ``(n_samples,)``.
        """
        X = self.preprocess(X_raw)
        return self.model.predict(X, verbose=0).ravel()

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        """
        Return binary class predictions (0 = healthy, 1 = faulty).
        """
        proba = self.predict_proba(X_raw)
        return (proba >= self.threshold).astype(int)

    def predict_single(self, x: np.ndarray) -> dict:
        """
        Classify a single FFT vector.

        Parameters
        ----------
        x:
            1-D array of FFT magnitudes, shape ``(n_features,)``.

        Returns
        -------
        dict with keys ``label`` (int), ``class_name`` (str),
        ``probability`` (float), ``inference_ms`` (float).
        """
        t0 = time.perf_counter()
        proba = self.predict_proba(x[np.newaxis, :])[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000

        label = int(proba >= self.threshold)
        result = {
            "label":        label,
            "class_name":   "Faulty" if label else "Healthy",
            "probability":  float(proba),
            "inference_ms": elapsed_ms,
        }
        logger.debug("Inference result: %s (%.3f ms)", result["class_name"], elapsed_ms)
        return result

    # ─────────────────────────────────────────────────────────────────────────

    def benchmark(
        self,
        X_raw: np.ndarray,
        n_runs: int = 100,
        warmup: int = 10,
    ) -> dict:
        """
        Measure latency statistics over *n_runs* predictions.

        Parameters
        ----------
        X_raw:
            Sample or batch of inputs.
        n_runs:
            Number of timed inference calls.
        warmup:
            Calls before timing begins (JIT / TF warm-up).

        Returns
        -------
        dict with ``mean_ms``, ``std_ms``, ``min_ms``, ``max_ms``.
        """
        X = self.preprocess(X_raw)

        # Warm-up
        for _ in range(warmup):
            self.model.predict(X[:1], verbose=0)

        times: list[float] = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            self.model.predict(X[:1], verbose=0)
            times.append((time.perf_counter() - t0) * 1000)

        stats = {
            "mean_ms": float(np.mean(times)),
            "std_ms":  float(np.std(times)),
            "min_ms":  float(np.min(times)),
            "max_ms":  float(np.max(times)),
            "n_runs":  n_runs,
        }
        logger.info(
            "Benchmark — mean: %.3f ms ± %.3f ms  (min: %.3f | max: %.3f)",
            stats["mean_ms"], stats["std_ms"], stats["min_ms"], stats["max_ms"],
        )
        return stats