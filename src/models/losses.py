"""
losses.py
=========
Custom loss functions for imbalanced binary classification.

The standard ``binary_crossentropy`` works well when classes are balanced.
For imbalanced datasets this module provides alternatives.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras


class FocalLoss(keras.losses.Loss):
    """
    Binary Focal Loss (Lin et al., 2017).

    Focal loss down-weights easy examples and focuses training on hard
    misclassified examples. Particularly effective for imbalanced datasets.

    .. math::
        FL(p_t) = -\\alpha_t (1 - p_t)^\\gamma \\log(p_t)

    Parameters
    ----------
    alpha:
        Weighting factor for the positive class (default 0.25).
    gamma:
        Focusing exponent (default 2.0). Higher → more focus on hard examples.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        name: str = "focal_loss",
    ) -> None:
        super().__init__(name=name)
        self.alpha = alpha
        self.gamma = gamma

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        bce = -(y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_t = y_true * self.alpha + (1 - y_true) * (1 - self.alpha)
        focal_weight = alpha_t * tf.pow(1.0 - p_t, self.gamma)

        return tf.reduce_mean(focal_weight * bce)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update({"alpha": self.alpha, "gamma": self.gamma})
        return cfg


def get_loss(loss_name: str = "binary_crossentropy") -> keras.losses.Loss | str:
    """
    Return a Keras loss by name, including custom losses.

    Parameters
    ----------
    loss_name:
        ``'binary_crossentropy'`` or ``'focal_loss'``.
    """
    if loss_name == "focal_loss":
        return FocalLoss()
    return loss_name  # Keras resolves built-in names automatically