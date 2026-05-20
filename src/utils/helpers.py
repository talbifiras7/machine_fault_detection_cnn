"""
helpers.py
==========
Miscellaneous reusable utilities shared across the project.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.utils.logger import get_logger

logger = get_logger(__name__)


# Config loading

def load_yaml(path: str | Path) -> dict[str, Any]:
    """
    Load a YAML file and return its contents as a dictionary.

    Parameters
    ----------
    path:
        Path to the ``.yaml`` file.

    Returns
    -------
    dict
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r") as f:
        cfg = yaml.safe_load(f)
    logger.debug("Loaded YAML config: %s", path)
    return cfg


def load_all_configs(config_dir: str | Path = "configs") -> dict[str, Any]:
    """
    Load all three YAML configs and merge them into a single flat dict
    under keys ``data``, ``model``, ``training``.
    """
    config_dir = Path(config_dir)
    configs = {}
    for name in ("data_config", "model_config", "train_config"):
        cfg = load_yaml(config_dir / f"{name}.yaml")
        configs.update(cfg)
    return configs


# File I/O

def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """Serialise *data* to a JSON file, creating parent directories."""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w") as f:
        json.dump(data, f, indent=2, default=_json_serialiser)
    logger.info("Saved JSON → %s", path)


def _json_serialiser(obj: Any) -> Any:
    """Handle non-serialisable NumPy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")

# Timing

class Timer:
    """
    Simple context-manager / manual timer.

    Usage::

        with Timer("model inference") as t:
            model.predict(x)
        print(t.elapsed_ms, "ms")
    """

    def __init__(self, label: str = "") -> None:
        self.label = label
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
        if self.label:
            logger.info("[Timer] %s: %.3f ms", self.label, self.elapsed_ms)


# Model memory estimation

def estimate_model_memory(n_params: int, dtype_bytes: int = 4) -> dict[str, float]:
    """
    Estimate model weight memory.

    Parameters
    ----------
    n_params:
        Total trainable parameter count.
    dtype_bytes:
        Bytes per parameter (4 = float32, 1 = int8 quantised).

    Returns
    -------
    dict with keys ``bytes``, ``kilobytes``, ``megabytes``.
    """
    total = n_params * dtype_bytes
    return {
        "bytes": total,
        "kilobytes": total / 1024,
        "megabytes": total / (1024 ** 2),
    }


def print_memory_report(n_params: int) -> None:
    """Print float32 and int8 memory estimates side by side."""
    f32 = estimate_model_memory(n_params, 4)
    i8 = estimate_model_memory(n_params, 1)
    logger.info(
        "Memory footprint — float32: %.2f KB | int8 (quantised): %.2f KB",
        f32["kilobytes"],
        i8["kilobytes"],
    )