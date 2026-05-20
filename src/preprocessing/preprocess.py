"""
preprocess.py
=============
Feature normalisation, missing-value imputation, and train/val/test splitting.

All fitted artefacts (scaler) are persisted to disk so the same
transformation can be applied identically at inference time without
re-fitting.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Type alias
Scaler = StandardScaler | MinMaxScaler

# Imputation

def impute_missing(X: np.ndarray, strategy: str = "median") -> np.ndarray:
    """
    Fill NaN values column-wise.

    Parameters
    ----------
    X:
        Feature matrix (n_samples, n_features).
    strategy:
        ``'median'`` or ``'mean'``.

    Returns
    -------
    np.ndarray with NaN values replaced.
    """
    if not np.isnan(X).any():
        logger.debug("No missing values found; skipping imputation.")
        return X

    logger.warning("NaN values detected — applying %s imputation.", strategy)
    X = X.copy()
    for col in range(X.shape[1]):
        mask = np.isnan(X[:, col])
        if mask.any():
            fill = np.nanmedian(X[:, col]) if strategy == "median" else np.nanmean(X[:, col])
            X[mask, col] = fill
    return X

# Normalisation

def build_scaler(scaler_type: str = "standard") -> Scaler:
    """
    Instantiate a scaler.

    Parameters
    ----------
    scaler_type:
        ``'standard'`` (zero-mean unit-variance) or ``'minmax'`` ([0, 1]).
    """
    if scaler_type == "standard":
        return StandardScaler()
    elif scaler_type == "minmax":
        return MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaler_type: {scaler_type!r}")


def fit_scaler(X_train: np.ndarray, scaler_type: str = "standard") -> Scaler:
    """
    Fit scaler on *training* data only to prevent data leakage.

    Returns
    -------
    Fitted scaler instance.
    """
    scaler = build_scaler(scaler_type)
    scaler.fit(X_train)
    logger.info("Scaler (%s) fitted on training data.", scaler_type)
    return scaler


def apply_scaler(X: np.ndarray, scaler: Scaler) -> np.ndarray:
    """Apply a pre-fitted scaler to a feature matrix."""
    return scaler.transform(X).astype(np.float32)


def save_scaler(scaler: Scaler, path: str | Path) -> None:
    """Persist a fitted scaler to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(scaler, f)
    logger.info("Scaler saved → %s", path)


def load_scaler(path: str | Path) -> Scaler:
    """Load a persisted scaler from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Scaler not found: {path}")
    with path.open("rb") as f:
        scaler = pickle.load(f)
    logger.info("Scaler loaded ← %s", path)
    return scaler

# Train / val / test split

def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Stratified train / validation / test split.

    Parameters
    ----------
    X, y:
        Feature matrix and label vector.
    train_ratio, val_ratio, test_ratio:
        Fractions that must sum to 1.0.
    random_seed:
        RNG seed for reproducibility.

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    # First split: train vs (val + test)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y,
        test_size=1.0 - train_ratio,
        stratify=y,
        random_state=random_seed,
    )

    # Second split: val vs test
    relative_val = val_ratio / (val_ratio + test_ratio)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp,
        test_size=1.0 - relative_val,
        stratify=y_tmp,
        random_state=random_seed,
    )

    logger.info(
        "Split — train: %d | val: %d | test: %d",
        len(X_tr), len(X_val), len(X_te),
    )
    return X_tr, X_val, X_te, y_tr, y_val, y_te

# Class weights (imbalance handling)

def compute_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """
    Compute balanced class weights for use with ``model.fit(class_weight=…)``.

    Returns
    -------
    dict mapping class integer → weight float.
    """
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    cw = {int(c): float(w) for c, w in zip(classes, weights)}
    logger.info("Class weights: %s", cw)
    return cw

# Full preprocessing pipeline (convenience wrapper)

def preprocess_pipeline(
    X: np.ndarray,
    y: np.ndarray,
    scaler_type: str = "standard",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    scaler_save_path: Optional[str | Path] = None,
) -> dict:
    """
    End-to-end preprocessing: impute → split → scale → (optionally) save scaler.

    Returns
    -------
    dict with keys:
        ``X_train``, ``X_val``, ``X_test``,
        ``y_train``, ``y_val``, ``y_test``,
        ``scaler``, ``class_weights``
    """
    # 1. Impute
    X = impute_missing(X)

    # 2. Split (fit scaler only on train!)
    X_tr, X_val, X_te, y_tr, y_val, y_te = split_dataset(
        X, y, train_ratio, val_ratio, test_ratio, random_seed
    )

    # 3. Fit + apply scaler
    scaler = fit_scaler(X_tr, scaler_type)
    X_tr  = apply_scaler(X_tr,  scaler)
    X_val = apply_scaler(X_val, scaler)
    X_te  = apply_scaler(X_te,  scaler)

    # 4. Persist scaler
    if scaler_save_path:
        save_scaler(scaler, scaler_save_path)

    # 5. Class weights
    cw = compute_class_weights(y_tr)

    return {
        "X_train": X_tr,
        "X_val":   X_val,
        "X_test":  X_te,
        "y_train": y_tr,
        "y_val":   y_val,
        "y_test":  y_te,
        "scaler":  scaler,
        "class_weights": cw,
    }