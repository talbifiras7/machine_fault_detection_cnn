"""
seed.py
=======
Global reproducibility utilities.

Call ``set_global_seed(seed)`` once at the very start of any entry-point
script to make all random operations deterministic across Python, NumPy,
and TensorFlow.
"""

from __future__ import annotations

import os
import random

import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


def set_global_seed(seed: int = 42) -> None:
    """
    Set random seeds for Python stdlib, NumPy, and TensorFlow.

    Parameters
    ----------
    seed:
        Integer seed value (default 42).
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import tensorflow as tf  # noqa: PLC0415
        tf.random.set_seed(seed)
        logger.info("TensorFlow random seed set to %d", seed)
    except ImportError:
        logger.warning("TensorFlow not available; skipping TF seed.")

    logger.info("Global random seed set to %d", seed)