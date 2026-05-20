"""
cnn1d.py
========
Lightweight 1D CNN for vibration FFT fault detection.

Architecture rationale
----------------------
FFT vibration data is a 1-D spectral signal (1024 frequency bins) where
fault signatures manifest as local spectral peaks or band-energy shifts.
A hierarchy of Conv1D layers is ideal:

    Layer               Why
    ─────────────────── ─────────────────────────────────────────────────────
    Conv1D (7-tap)      Wide receptive field → captures coarse spectral bands
    Conv1D (5-tap)      Medium features → inter-band energy patterns
    Conv1D (3-tap)      Fine features → precise frequency peaks
    BatchNorm           Stabilises training; folds into weights at TFLite export
    MaxPool             Reduces temporal dimension; improves translational invariance
    GlobalAveragePool   Replaces Flatten; produces fixed-size output regardless
                        of input length; dramatically reduces parameter count;
                        directly embeds-friendly (no reshape needed)
    Dropout             Regularisation → generalisation
    Dense (64)          Compact classifier head
    Sigmoid             Binary probability output

STM32 / TFLite considerations
------------------------------
- No LSTM / GRU (too slow for MCU inference)
- No large Dense layers (expensive on MCU)
- GlobalAvgPool preferred over Flatten (portable across input lengths)
- BatchNorm weights fold into Conv1D at TFLite conversion → free at inference
- int8 quantisation reduces model from ~180 KB (float32) to ~45 KB
- All ops in TFLite builtin op set → no custom ops needed
- Compatible with STM32Cube.AI and TF Micro
"""

from __future__ import annotations

from typing import Any

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src.utils.logger import get_logger
from src.utils.helpers import print_memory_report

logger = get_logger(__name__)


def _conv_block(
    x: tf.Tensor,
    filters: int,
    kernel_size: int,
    pool_size: int,
    dropout: float,
    use_batch_norm: bool,
    l2_lambda: float | None,
    block_idx: int,
) -> tf.Tensor:
    """
    One convolutional block:
      Conv1D → BatchNorm (optional) → ReLU → MaxPool → Dropout

    Parameters
    ----------
    x:             Input tensor.
    filters:       Number of Conv1D filters.
    kernel_size:   Convolution kernel width.
    pool_size:     MaxPool window size.
    dropout:       Dropout rate after pooling.
    use_batch_norm: Whether to insert BatchNormalization.
    l2_lambda:     L2 regularisation coefficient (None = no regularisation).
    block_idx:     Block index used for naming layers.
    """
    prefix = f"block{block_idx}"

    reg = regularizers.L2(l2_lambda) if l2_lambda else None

    x = layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="same",             # preserve temporal length
        use_bias=not use_batch_norm,  # bias redundant when BN follows
        kernel_regularizer=reg,
        name=f"{prefix}_conv",
    )(x)

    if use_batch_norm:
        x = layers.BatchNormalization(name=f"{prefix}_bn")(x)

    x = layers.Activation("relu", name=f"{prefix}_relu")(x)
    x = layers.MaxPooling1D(pool_size=pool_size, name=f"{prefix}_pool")(x)
    x = layers.Dropout(rate=dropout, name=f"{prefix}_drop")(x)

    return x


def build_model(
    input_length: int = 1024,
    input_channels: int = 1,
    conv_blocks: list[dict[str, Any]] | None = None,
    use_global_avg_pool: bool = True,
    dense_units: int = 64,
    dense_dropout: float = 0.3,
    output_units: int = 1,
    output_activation: str = "sigmoid",
    use_batch_norm: bool = True,
    l2_lambda: float | None = None,
) -> keras.Model:
    """
    Build and return the lightweight 1D CNN model.

    Parameters
    ----------
    input_length:
        Number of FFT bins (time-steps for Conv1D).
    input_channels:
        Number of channels (1 for single-axis vibration signal).
    conv_blocks:
        List of dicts, each with keys ``filters``, ``kernel_size``,
        ``pool_size``, ``dropout``. Defaults to 3-block pyramid.
    use_global_avg_pool:
        Use GlobalAveragePooling1D instead of Flatten (recommended for MCU).
    dense_units:
        Units in the fully-connected classification head.
    dense_dropout:
        Dropout rate in the head.
    output_units:
        Output neurons (1 for binary, N for multi-class).
    output_activation:
        Final activation (``'sigmoid'`` for binary, ``'softmax'`` for multi).
    use_batch_norm:
        Enable BatchNormalization in conv blocks.
    l2_lambda:
        L2 regularisation coefficient; ``None`` disables it.

    Returns
    -------
    keras.Model — uncompiled.
    """
    if conv_blocks is None:
        conv_blocks = [
            {"filters": 32,  "kernel_size": 7, "pool_size": 2, "dropout": 0.20},
            {"filters": 64,  "kernel_size": 5, "pool_size": 2, "dropout": 0.20},
            {"filters": 128, "kernel_size": 3, "pool_size": 2, "dropout": 0.25},
        ]

    # ── Input ─────────────────────────────────────────────────────────────────
    inputs = keras.Input(
        shape=(input_length, input_channels),
        name="fft_input",
    )
    x = inputs

    # ── Convolutional backbone ────────────────────────────────────────────────
    for idx, blk in enumerate(conv_blocks, start=1):
        x = _conv_block(
            x,
            filters=blk["filters"],
            kernel_size=blk["kernel_size"],
            pool_size=blk["pool_size"],
            dropout=blk["dropout"],
            use_batch_norm=use_batch_norm,
            l2_lambda=l2_lambda,
            block_idx=idx,
        )

    # ── Spatial aggregation ───────────────────────────────────────────────────
    if use_global_avg_pool:
        # GlobalAveragePooling1D: averages across the temporal dimension
        # Output shape: (batch, filters_last_block)
        # Preferred over Flatten for MCU because:
        #   1. Fixed output size regardless of input length variation
        #   2. No reshape / stride arithmetic needed at export
        x = layers.GlobalAveragePooling1D(name="gap")(x)
    else:
        x = layers.Flatten(name="flatten")(x)

    # ── Classification head ───────────────────────────────────────────────────
    x = layers.Dense(dense_units, activation="relu", name="head_dense")(x)
    x = layers.Dropout(rate=dense_dropout, name="head_drop")(x)
    outputs = layers.Dense(output_units, activation=output_activation, name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="FaultDetector1DCNN")
    return model


def build_model_from_config(cfg: dict) -> keras.Model:
    """
    Construct model from the ``model`` section of a merged config dict.

    Parameters
    ----------
    cfg:
        Dict containing a ``model`` key (as loaded from ``model_config.yaml``).
    """
    m = cfg["model"]
    return build_model(
        input_length=m["input_length"],
        input_channels=m["input_channels"],
        conv_blocks=m.get("conv_blocks"),
        use_global_avg_pool=m.get("use_global_avg_pool", True),
        dense_units=m.get("dense_units", 64),
        dense_dropout=m.get("dense_dropout", 0.3),
        output_units=m.get("output_units", 1),
        output_activation=m.get("output_activation", "sigmoid"),
        use_batch_norm=m.get("use_batch_norm", True),
        l2_lambda=m.get("l2_lambda") if m.get("kernel_regularizer") else None,
    )


def compile_model(
    model: keras.Model,
    learning_rate: float = 0.001,
    loss: str = "binary_crossentropy",
    metrics: list[str] | None = None,
) -> keras.Model:
    """
    Compile model with Adam optimiser and specified metrics.

    Parameters
    ----------
    model:
        Uncompiled Keras model.
    learning_rate:
        Initial learning rate for Adam.
    loss:
        Keras loss function name.
    metrics:
        List of metric names. Defaults to accuracy + AUC.

    Returns
    -------
    Compiled model (same object, mutated in place).
    """
    if metrics is None:
        metrics = [
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ]

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=metrics,
    )
    return model


def log_model_info(model: keras.Model) -> None:
    """Print model summary and memory footprint estimates."""
    model.summary(print_fn=logger.info)
    n_params = int(model.count_params())
    logger.info("Total parameters: %d", n_params)
    print_memory_report(n_params)