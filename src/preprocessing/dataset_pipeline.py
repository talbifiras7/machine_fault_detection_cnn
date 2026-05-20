"""
dataset_pipeline.py
===================
Build ``tf.data.Dataset`` pipelines from NumPy arrays.

Designed for efficient GPU/CPU training:
- Shuffling (training set only)
- Batching
- Prefetching (AUTOTUNE)
- Adds channel dimension: (n_features,) → (n_features, 1) for Conv1D

All transforms are deterministic given the same seed so experiments are
reproducible.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from src.utils.logger import get_logger

logger = get_logger(__name__)

AUTOTUNE = tf.data.AUTOTUNE


def _add_channel_dim(
    X: tf.Tensor, y: tf.Tensor
) -> tuple[tf.Tensor, tf.Tensor]:
    """Expand last axis: (n_features,) → (n_features, 1)."""
    return tf.expand_dims(X, axis=-1), y


def build_tf_dataset(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = False,
    shuffle_buffer: int = 1000,
    prefetch_buffer: int = AUTOTUNE,
    seed: int = 42,
) -> tf.data.Dataset:
    """
    Create a ``tf.data.Dataset`` from NumPy arrays.

    Parameters
    ----------
    X:
        Feature matrix ``(n_samples, n_features)``, dtype float32.
    y:
        Label vector ``(n_samples,)``, dtype int32 / float32.
    batch_size:
        Number of samples per batch.
    shuffle:
        Whether to shuffle the dataset each epoch (set True for training).
    shuffle_buffer:
        Buffer size for shuffling.
    prefetch_buffer:
        Number of batches to prefetch (``AUTOTUNE = -1`` is recommended).
    seed:
        RNG seed used for shuffling.

    Returns
    -------
    tf.data.Dataset — batched, optionally shuffled, prefetched,
    with shape ``(batch, n_features, 1)``.
    """
    X = X.astype(np.float32)
    y = y.astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices((X, y))

    if shuffle:
        ds = ds.shuffle(buffer_size=shuffle_buffer, seed=seed, reshuffle_each_iteration=True)

    ds = ds.map(_add_channel_dim, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(buffer_size=prefetch_buffer if prefetch_buffer != -1 else AUTOTUNE)

    logger.info(
        "tf.data.Dataset built — samples: %d | batch_size: %d | shuffle: %s",
        len(X), batch_size, shuffle,
    )
    return ds


def build_all_datasets(
    splits: dict,
    batch_size: int = 64,
    shuffle_buffer: int = 1000,
    prefetch_buffer: int = AUTOTUNE,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Convenience wrapper: build train, val, and test tf.data.Dataset objects.

    Parameters
    ----------
    splits:
        Dict with keys ``X_train``, ``y_train``, ``X_val``, ``y_val``,
        ``X_test``, ``y_test`` (as returned by ``preprocess_pipeline``).
    batch_size, shuffle_buffer, prefetch_buffer, seed:
        Forwarded to ``build_tf_dataset``.

    Returns
    -------
    (train_ds, val_ds, test_ds) — all ``tf.data.Dataset`` objects.
    """
    train_ds = build_tf_dataset(
        splits["X_train"], splits["y_train"],
        batch_size=batch_size,
        shuffle=True,
        shuffle_buffer=shuffle_buffer,
        prefetch_buffer=prefetch_buffer,
        seed=seed,
    )
    val_ds = build_tf_dataset(
        splits["X_val"], splits["y_val"],
        batch_size=batch_size,
        shuffle=False,
        prefetch_buffer=prefetch_buffer,
        seed=seed,
    )
    test_ds = build_tf_dataset(
        splits["X_test"], splits["y_test"],
        batch_size=batch_size,
        shuffle=False,
        prefetch_buffer=prefetch_buffer,
        seed=seed,
    )
    return train_ds, val_ds, test_ds