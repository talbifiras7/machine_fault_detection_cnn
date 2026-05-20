"""
trainer.py
==========
High-level training orchestration.

The ``Trainer`` class wires together:
  - Model compilation
  - Callback construction
  - Class-weight application
  - ``model.fit()`` execution
  - History serialisation
  - Final model saving
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.training.callbacks import build_callbacks
from src.utils.helpers import ensure_dir, save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Trainer:
    """
    Encapsulates the full training loop for the fault-detection model.

    Parameters
    ----------
    model:
        Compiled Keras model.
    cfg:
        Merged config dict (contains ``training`` key).
    """

    def __init__(self, model: keras.Model, cfg: dict) -> None:
        self.model = model
        self.cfg   = cfg
        self.tr    = cfg["training"]
        self.history: keras.callbacks.History | None = None

        # Ensure output directories exist
        for key in ("models_dir", "figures_dir", "metrics_dir", "logs_dir"):
            ensure_dir(self.tr[key])

    # Public API

    def train(
        self,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        class_weights: Optional[dict[int, float]] = None,
    ) -> keras.callbacks.History:
        """
        Run the training loop.

        Parameters
        ----------
        train_ds:
            Batched, shuffled training tf.data.Dataset.
        val_ds:
            Batched validation tf.data.Dataset.
        class_weights:
            Optional dict mapping class index → weight (for imbalance handling).

        Returns
        -------
        Keras History object.
        """
        callbacks = build_callbacks(self.cfg)

        logger.info("Starting training — epochs: %d", self.tr["epochs"])

        self.history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.tr["epochs"],
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1,
        )

        self._save_history()
        self._save_final_model()

        logger.info("Training complete.")
        return self.history

    # Private helpers

    def _save_history(self) -> None:
        """Persist training history to JSON."""
        if self.history is None:
            return
        hist_path = Path(self.tr["metrics_dir"]) / "training_history.json"
        save_json(self.history.history, hist_path)
        logger.info("Training history saved → %s", hist_path)

    def _save_final_model(self) -> None:
        """Save the final model (last epoch weights, regardless of best)."""
        final_path = Path(self.tr["models_dir"]) / self.tr.get("final_model_name", "final_model.keras")
        self.model.save(str(final_path))
        logger.info("Final model saved → %s", final_path)

    def load_best_model(self) -> keras.Model:
        """
        Load the best checkpoint saved by ``ModelCheckpoint``.

        Returns
        -------
        keras.Model — loaded from the best checkpoint path.
        """
        best_path = Path(self.tr["models_dir"]) / self.tr["best_model_name"]
        if not best_path.exists():
            raise FileNotFoundError(f"Best model not found: {best_path}")
        logger.info("Loading best model ← %s", best_path)
        return keras.models.load_model(str(best_path))