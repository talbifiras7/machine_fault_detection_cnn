"""
callbacks.py
============
Factory functions for Keras training callbacks.

Each function returns a configured callback object.  Combine them in
``trainer.py`` to form the callback list passed to ``model.fit()``.
"""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from src.utils.logger import get_logger

logger = get_logger(__name__)


def early_stopping_callback(
    monitor: str = "val_loss",
    patience: int = 12,
    restore_best_weights: bool = True,
    min_delta: float = 1e-4,
) -> keras.callbacks.EarlyStopping:
    """
    Stop training when the monitored metric stops improving.

    Parameters
    ----------
    monitor:
        Quantity to monitor.
    patience:
        Number of epochs with no improvement before stopping.
    restore_best_weights:
        Restore model weights from the best epoch on stop.
    min_delta:
        Minimum change to qualify as an improvement.
    """
    cb = keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=patience,
        restore_best_weights=restore_best_weights,
        min_delta=min_delta,
        verbose=1,
    )
    logger.debug("EarlyStopping: monitor=%s, patience=%d", monitor, patience)
    return cb


def reduce_lr_callback(
    monitor: str = "val_loss",
    factor: float = 0.5,
    patience: int = 6,
    min_lr: float = 1e-5,
    verbose: int = 1,
) -> keras.callbacks.ReduceLROnPlateau:
    """
    Reduce learning rate when a metric plateaus.

    Parameters
    ----------
    monitor:
        Quantity to monitor.
    factor:
        Factor by which the LR will be reduced.
    patience:
        Epochs with no improvement before reduction.
    min_lr:
        Lower bound on the learning rate.
    """
    cb = keras.callbacks.ReduceLROnPlateau(
        monitor=monitor,
        factor=factor,
        patience=patience,
        min_lr=min_lr,
        verbose=verbose,
    )
    logger.debug(
        "ReduceLROnPlateau: monitor=%s, factor=%.2f, patience=%d",
        monitor, factor, patience,
    )
    return cb


def model_checkpoint_callback(
    filepath: str | Path,
    monitor: str = "val_loss",
    save_best_only: bool = True,
    save_weights_only: bool = False,
) -> keras.callbacks.ModelCheckpoint:
    """
    Save the best model (or weights) to disk during training.

    Parameters
    ----------
    filepath:
        Path (template) to save model. May contain ``{epoch}`` and
        ``{val_loss:.4f}`` etc.
    monitor:
        Quantity to monitor for ``save_best_only``.
    save_best_only:
        Only overwrite when the model improves.
    save_weights_only:
        If True, only the weights are saved (not full model).
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    cb = keras.callbacks.ModelCheckpoint(
        filepath=str(filepath),
        monitor=monitor,
        save_best_only=save_best_only,
        save_weights_only=save_weights_only,
        verbose=1,
    )
    logger.debug("ModelCheckpoint → %s", filepath)
    return cb


def tensorboard_callback(
    log_dir: str | Path,
    histogram_freq: int = 1,
) -> keras.callbacks.TensorBoard:
    """
    Log training metrics for TensorBoard visualisation.

    Parameters
    ----------
    log_dir:
        Directory to write TensorBoard event files.
    histogram_freq:
        Frequency (in epochs) at which to compute weight histograms.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    cb = keras.callbacks.TensorBoard(
        log_dir=str(log_dir),
        histogram_freq=histogram_freq,
        write_graph=True,
    )
    logger.debug("TensorBoard logging → %s", log_dir)
    return cb


def csv_logger_callback(
    filepath: str | Path,
    separator: str = ",",
    append: bool = False,
) -> keras.callbacks.CSVLogger:
    """
    Stream per-epoch metrics to a CSV file.

    Parameters
    ----------
    filepath:
        Output CSV path.
    separator:
        Delimiter character.
    append:
        Append to existing file (useful for resumed training).
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    return keras.callbacks.CSVLogger(str(filepath), separator=separator, append=append)


def build_callbacks(cfg: dict) -> list[keras.callbacks.Callback]:
    """
    Build the full callback list from the merged config dict.

    Parameters
    ----------
    cfg:
        Merged config with ``training`` key.

    Returns
    -------
    List of configured Keras callbacks.
    """
    tr = cfg["training"]

    callbacks: list[keras.callbacks.Callback] = []

    # EarlyStopping
    es_cfg = tr.get("early_stopping", {})
    callbacks.append(
        early_stopping_callback(
            monitor=es_cfg.get("monitor", "val_loss"),
            patience=es_cfg.get("patience", 12),
            restore_best_weights=es_cfg.get("restore_best_weights", True),
            min_delta=es_cfg.get("min_delta", 1e-4),
        )
    )

    # ReduceLROnPlateau
    lr_cfg = tr.get("reduce_lr", {})
    callbacks.append(
        reduce_lr_callback(
            monitor=lr_cfg.get("monitor", "val_loss"),
            factor=lr_cfg.get("factor", 0.5),
            patience=lr_cfg.get("patience", 6),
            min_lr=lr_cfg.get("min_lr", 1e-5),
        )
    )

    # ModelCheckpoint
    ckpt_path = Path(tr["models_dir"]) / tr["best_model_name"]
    ckpt_cfg = tr.get("checkpoint", {})
    callbacks.append(
        model_checkpoint_callback(
            filepath=ckpt_path,
            monitor=ckpt_cfg.get("monitor", "val_loss"),
            save_best_only=ckpt_cfg.get("save_best_only", True),
            save_weights_only=ckpt_cfg.get("save_weights_only", False),
        )
    )

    # TensorBoard (optional)
    if tr.get("tensorboard", {}).get("enabled", True):
        callbacks.append(
            tensorboard_callback(
                log_dir=Path(tr["logs_dir"]) / "tensorboard",
                histogram_freq=tr["tensorboard"].get("histogram_freq", 1),
            )
        )

    # CSV Logger
    callbacks.append(
        csv_logger_callback(
            filepath=Path(tr["metrics_dir"]) / "training_log.csv",
        )
    )

    logger.info("Registered %d callbacks.", len(callbacks))
    return callbacks