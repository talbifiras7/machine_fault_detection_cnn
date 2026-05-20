"""
logger.py
=========
Centralised logging configuration for the fault-detection project.

All modules obtain a logger via ``get_logger(__name__)`` so log output
is consistent, timestamped, and simultaneously written to console and a
rotating file under ``outputs/logs/``.
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


_LOGGERS: dict[str, logging.Logger] = {}


def get_logger(
    name: str,
    log_dir: str | Path = "outputs/logs",
    level: int = logging.INFO,
    max_bytes: int = 5 * 1024 * 1024,   # 5 MB
    backup_count: int = 3,
) -> logging.Logger:
    """
    Return (or create) a named logger that writes to console + rotating file.

    Parameters
    ----------
    name:
        Logger name — typically ``__name__`` of the calling module.
    log_dir:
        Directory where the log file is written.
    level:
        Logging level (default INFO).
    max_bytes:
        Maximum size of each log file before rotation.
    backup_count:
        Number of rotated backup files to keep.

    Returns
    -------
    logging.Logger
    """
    if name in _LOGGERS:
        return _LOGGERS[name]

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        _LOGGERS[name] = logger
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(
        log_path / "fault_detection.log",
        maxBytes=max_bytes,
        backupCount=backup_count,
    )
    fh.setLevel(level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.propagate = False
    _LOGGERS[name] = logger
    return logger