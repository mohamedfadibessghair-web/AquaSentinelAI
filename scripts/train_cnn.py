#!/usr/bin/env python
"""
Train CNN classifier for Track A (Supervised Classification) using PyTorch Lightning.

Usage:
    python scripts/train_cnn.py --config configs/track_a.yaml --model-config configs/model_cnn.yaml
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import mlflow
import torch
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.dl import SpectralCNN1D, TinyCNN2D, MultiScaleCNN2D
from models.dl.lightning_module import (
    LitClassifier,
    SpectralDataset,
    PatchDataset,
    AquaSentinelDataModule,
    train_model,
    create_lit_model,
)
from evaluation import compute_all_metrics
from evaluation.metrics import confusion_matrix_df


def setup_logging():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_data(data_dir: str, split: str = "train") -> tuple:
    """Load train/val/test data."""
    data_dir = Path(data_dir)
    df = pd.read_parquet(data_dir / f"{split}.parquet")
    return df


def prepare_features(df: pd.DataFrame, config: dict) -> tuple:
    """Extract features, labels, and groups from DataFrame."""
    exclude_cols = ['label', 'lake_id', 'h3_cell_id', 'group', 'acquisition_date', 'date']
    meta_cols = [c for c in df.columns if c.startswith('meta_')]
    exclude_cols.extend(meta_cols)

    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols].values
    y = df['label'].values if 'label' in df.columns else None
    groups = df['lake_id'].values if 'lake_id' in df.columns else None
    dates = pd.to_datetime(df['acquisition_date']).values if 'acquisition_date' in df.columns else None

    return X, y, groups, dates, feature_cols


def main():
    parser = argparse.ArgumentParser(description="Train CNN for Track A")
    parser.add_argument("--config", default="configs/track_a.yaml", help="Data config")
    parser.add_argument("--model-config", default="configs/model_cnn.yaml", help="Model config")
    parser.add_argument("--data-dir", default="data/processed/track_a", help="Processed data directory")
    parser.add_argument("--mlflow-experiment", default="track_a_cnn", help="MLflow experiment name")
    parser.add_argument("--run-name", default=None, help="MLflow run name")
    parser.add_argument("--model-type", default=None, choices=['spectral_cnn', 'tiny_cnn_2d', 'multiscale_cnn_2d'],
                        help="Override model type from config")
    args = parser.parse_args()

    setup_logging()

    data_config = load_config(args.config)
    model_config = load_config(args.model_config)

    mlflow.set_experiment(args.mlflow_experiment)
    with mlflow.start_run(run_name=args.run_name) as run:
        run_id = run.info.run_id
        logger.info(f"MLflow run: {run_id}")

        data_dir = Path(args.data_dir)
        train_df = load_data(data_dir, "train")
        val_df = load_data(data_dir, "val")
        test_df = load_data(data_dir, "test")

        logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

        X_train, y_train, groups_train, dates_train, feature_cols = prepare_features(train_df, data_config)
        X_val, y_val, _, _, _ = prepare_features(val_df, data_config)
        X_test, y_test, groups_test, dates_test, _ = prepare_features(test_df, data_config)

        logger.info(f"Features: {len(feature_cols)}, Classes: {np.unique(y_train)}")

        # Model configuration
        model_cfg = model_config.get('model', {})
        training_cfg = model_config.get('training', {})

        model_name = args.model_type or model_cfg.get('name', 'spectral_cnn')
        n_bands = model_cfg.get('n_bands', len(feature_cols))
        n_classes = model_cfg.get('n_classes', len(np.unique(y_train)))

        # MLflow logging
        mlflow.log_params({
            **model_cfg,
            **training_cfg,
            'n_features': len(feature_cols),
            'n_train': len(X_train),
            'n_val': len(X_val),
            'n_test': len(X_test),
            'n_classes': n_classes,
            'model_name': model_name,
        })

        # Create datasets
        if model_name in ['spectral_cnn', 'spectral_cnn_attention']:
            # 1D spectral features
            train_ds = SpectralDataset(X_train, y_train)
            val_ds = SpectralDataset(X_val, y_val)
            test_ds = SpectralDataset(X_test, y_test)
        else:
            # 2D patches - need to reshape
            # For now, use spectral dataset as fallback
            logger.warning(f"Model {model_name} expects patches, using spectral features instead")
            train_ds = SpectralDataset(X_train, y_train)
            val_ds = SpectralDataset(X_val, y_val)
            test_ds = SpectralDataset(X_test, y_test)

        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=training_cfg.get('batch_size', 32),
            shuffle=True, num_workers=training_cfg.get('num_workers', 0)
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=training_cfg.get('batch_size', 32),
            shuffle=False, num_workers=training_cfg.get('num_workers', 0)
        )
        test_loader = torch.utils.data.DataLoader(
            test_ds, batch_size=training_cfg.get('batch_size', 32),
            shuffle=False, num_workers=training_cfg.get('num_workers', 0)
        )

        # Compute class weights
        classes, counts = np.unique(y_train, return_counts=True)
        class_weights = len(y_train) / (len(classes) * counts)
        class_weight_tensor = torch.zeros(n_classes)
        for cls, w in zip(classes, counts):
            class_weight_tensor[cls] = w

        # Create Lightning model
        lit_model = create_lit_model(
            model_name=model_name,
            model_kwargs={k: v for k, v in model_cfg.items() if k != 'name'},
            n_classes=n_classes,
            training_kwargs={
                'learning_rate': training_cfg.get('learning_rate', 1e-3),
                'weight_decay': training_cfg.get('weight_decay', 1e-4),
                'optimizer': training_cfg.get('optimizer', 'adamw'),
                'scheduler': training_cfg.get('scheduler', 'reduce_on_plateau'),
                'scheduler_params': training_cfg.get('scheduler_params', {}),
                'class_weights': class_weight_tensor.tolist(),
                'label_smoothing': training_cfg.get('label_smoothing', 0.1),
                'log_confusion_matrix': training_cfg.get('log_confusion_matrix', True),
            }
        )

        # MLflow logger for Lightning
        mlflow_logger = None
        try:
            from pytorch_lightning.loggers import MLFlowLogger
            mlflow_logger = MLFlowLogger(experiment_name=args.mlflow_experiment, run_id=run_id)
        except:
            logger.warning("MLFlowLogger not available, using default")

        # Train
        max_epochs = training_cfg.get('max_epochs', 50)
        trained_model, trainer = train_model(
            lit_model=lit_model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            test_dataloader=test_loader,
            max_epochs=max_epochs,
            accelerator=training_cfg.get('accelerator', 'cpu'),
            devices=training_cfg.get('devices', 1),
            precision=training_cfg.get('precision', '32-true'),
            logger=mlflow_logger,
            default_root_dir=f"lightning_logs/{run_id}",
        )

        # Evaluate on test
        trainer.test(trained_model, test_loader)

        # Get predictions for metrics
        all_preds = []
        all_targets = []
        all_probs = []

        trained_model.eval()
        with torch.no_grad():
            for batch in test_loader:
                x, y = batch
                logits = trained_model(x)
                probs = torch.softmax(logits, dim=1)
                preds = logits.argmax(dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        all_probs = np.array(all_probs)

        # Compute metrics
        test_metrics = compute_all_metrics(
            all_targets, all_preds, all_probs,
            class_names=['Low', 'Moderate', 'High']
        )

        logger.info(f"Test Macro F1: {test_metrics['macro_f1']:.4f}")
        logger.info(f"Test Balanced Acc: {test_metrics['balanced_accuracy']:.4f}")

        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))})

        # Confusion matrix
        cm_df = confusion_matrix_df(all_targets, all_preds, class_names=['Low', 'Moderate', 'High'], normalize='true')
        logger.info(f"\nConfusion Matrix:\n{cm_df}")

        # Save model
        model_path = Path("models") / f"cnn_model_{run_id}.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': trained_model.model.state_dict(),
            'model_name': model_name,
            'model_config': model_cfg,
            'feature_cols': feature_cols,
            'n_classes': n_classes,
        }, model_path)
        mlflow.log_artifact(str(model_path))

        # Log feature columns
        feature_cols_path = Path("models") / f"feature_columns_{run_id}.txt"
        feature_cols_path.write_text("\n".join(feature_cols))
        mlflow.log_artifact(str(feature_cols_path))

        logger.success(f"Training complete! Run ID: {run_id}")


if __name__ == "__main__":
    main()