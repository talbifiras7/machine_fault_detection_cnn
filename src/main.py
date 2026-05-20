"""
main.py
=======
End-to-end pipeline for vibration FFT fault detection.

Stages:
  1. Load & validate raw CSVs
  2. EDA — generate exploratory figures
  3. Preprocess: impute → split → normalise
  4. Build tf.data pipelines
  5. Build & compile 1D CNN
  6. Train with callbacks
  7. Evaluate on test set

Usage (from project root)::

    python -m src.main              # full pipeline
    python -m src.main --eda-only   # EDA figures only
    python -m src.main --skip-eda   # skip EDA, go straight to training
    python -m src.main --skip-train # evaluate an already-trained model
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH when running as __main__
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.validator import check_class_balance, validate_dataset
from src.data.loader import load_dataset
from src.evaluation.evaluate import evaluate_model
from src.models.cnn1d import build_model_from_config, compile_model, log_model_info
from src.preprocessing.dataset_pipeline import build_all_datasets
from src.preprocessing.preprocess import preprocess_pipeline
from src.training.trainer import Trainer
from src.utils.logger import get_logger
from src.utils.helpers import load_all_configs
from src.utils.seed import set_global_seed
from src.visualization.plotting import plot_training_curves
from src.visualization.eda import run_eda

logger = get_logger(__name__)


# Pipeline stages

def stage_load(cfg: dict) -> tuple:
    """Stage 1 — Load and validate raw CSVs."""
    logger.info("══ Stage 1/6: Load & Validate ══")
    data_cfg = cfg["data"]
    X, y = load_dataset(
        healthy_path=data_cfg["healthy_csv"],
        faulty_path=data_cfg["faulty_csv"],
        label_col=data_cfg["label_col"],
        feature_start_col=data_cfg["feature_start_col"],
    )
    validate_dataset(X, y, expected_n_features=data_cfg["n_features"])
    check_class_balance(y)
    return X, y


def stage_eda(cfg: dict) -> None:
    """Stage 2 — Exploratory Data Analysis figures."""
    logger.info("══ Stage 2/6: EDA ══")
    run_eda(cfg)


def stage_preprocess(X, y, cfg: dict) -> dict:
    """Stage 3 — Impute, split, normalise."""
    logger.info("══ Stage 3/6: Preprocess ══")
    data_cfg = cfg["data"]
    return preprocess_pipeline(
        X, y,
        scaler_type=data_cfg["scaler_type"],
        train_ratio=data_cfg["train_ratio"],
        val_ratio=data_cfg["val_ratio"],
        test_ratio=data_cfg["test_ratio"],
        random_seed=data_cfg["random_seed"],
        scaler_save_path=data_cfg["scaler_path"],
    )


def stage_build_datasets(splits: dict, cfg: dict):
    """Stage 4 — Build tf.data.Dataset objects."""
    logger.info("══ Stage 4/6: tf.data Pipelines ══")
    tr = cfg["training"]
    return build_all_datasets(
        splits,
        batch_size=tr["batch_size"],
        shuffle_buffer=tr["shuffle_buffer"],
        prefetch_buffer=tr["prefetch_buffer"],
        seed=cfg["data"]["random_seed"],
    )


def stage_build_model(cfg: dict):
    """Stage 5 — Build and compile the 1D CNN."""
    logger.info("══ Stage 5/6: Build Model ══")
    model = build_model_from_config(cfg)
    model = compile_model(
        model,
        learning_rate=cfg["training"]["learning_rate"],
        loss=cfg["training"]["loss"],
    )
    log_model_info(model)
    return model


def stage_train(model, train_ds, val_ds, splits: dict, cfg: dict):
    """Stage 6a — Train the model."""
    logger.info("══ Stage 6/6: Train ══")
    data_cfg = cfg["data"]

    # Use class weights only if configured (data is near-balanced here)
    class_weights = (
        splits.get("class_weights")
        if data_cfg.get("imbalance_strategy") == "class_weight"
        else None
    )

    trainer = Trainer(model, cfg)
    history = trainer.train(train_ds, val_ds, class_weights=class_weights)

    # Save training curves figure
    plot_training_curves(
        history.history,
        save_path=Path(cfg["training"]["figures_dir"]) / "training_curves.png",
    )
    return trainer


def stage_evaluate(model, splits: dict, cfg: dict) -> dict:
    """Stage 6b — Evaluate on held-out test set."""
    logger.info("══ Stage 6/6: Evaluate ══")
    tr_cfg = cfg["training"]
    return evaluate_model(
        model,
        splits["X_test"],
        splits["y_test"],
        class_names=cfg["data"]["class_names"],
        figures_dir=tr_cfg["figures_dir"],
        metrics_dir=tr_cfg["metrics_dir"],
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fault Detection — Training Pipeline")
    parser.add_argument("--config-dir",  default="configs",    help="Path to configs/ folder")
    parser.add_argument("--eda-only",    action="store_true",  help="Run EDA and exit")
    parser.add_argument("--skip-eda",    action="store_true",  help="Skip EDA stage")
    parser.add_argument("--skip-train",  action="store_true",  help="Skip training; evaluate existing model")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # Config + reproducibility seed
    cfg = load_all_configs(args.config_dir)
    set_global_seed(cfg["data"]["random_seed"])

    # ── EDA only ──────────────────────────────────────────────────────────────
    if args.eda_only:
        stage_eda(cfg)
        logger.info("EDA complete. Figures saved to: %s", cfg["training"]["figures_dir"])
        return

    # ── 1. Load ───────────────────────────────────────────────────────────────
    X, y = stage_load(cfg)

    # ── 2. EDA ────────────────────────────────────────────────────────────────
    if not args.skip_eda:
        stage_eda(cfg)

    # ── 3. Preprocess ─────────────────────────────────────────────────────────
    splits = stage_preprocess(X, y, cfg)

    # ── 4. tf.data pipelines ─────────────────────────────────────────────────
    train_ds, val_ds, _ = stage_build_datasets(splits, cfg)

    # ── 5. Model ──────────────────────────────────────────────────────────────
    model = stage_build_model(cfg)

    # ── 6. Train or load ──────────────────────────────────────────────────────
    if not args.skip_train:
        trainer = stage_train(model, train_ds, val_ds, splits, cfg)
        model = trainer.load_best_model()   # reload best checkpoint
    else:
        from tensorflow import keras
        model_path = Path(cfg["training"]["models_dir"]) / cfg["training"]["best_model_name"]
        logger.info("Loading existing model from %s", model_path)
        model = keras.models.load_model(str(model_path))

    # ── 7. Evaluate ───────────────────────────────────────────────────────────
    stage_evaluate(model, splits, cfg)

    logger.info("Pipeline complete ✓")
    logger.info("Figures  → %s", cfg["training"]["figures_dir"])
    logger.info("Metrics  → %s", cfg["training"]["metrics_dir"])
    logger.info("Models   → %s", cfg["training"]["models_dir"])


if __name__ == "__main__":
    main()
