#!/usr/bin/env python
"""
Train XGBoost classifier for Track A (Supervised Classification).

Usage:
    python scripts/train_xgb.py --config configs/track_a.yaml --model-config configs/model_xgb.yaml
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import mlflow
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.ml import XGBClassifier
from evaluation import compute_all_metrics, SpatialTemporalCV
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
    parser = argparse.ArgumentParser(description="Train XGBoost for Track A")
    parser.add_argument("--config", default="configs/track_a.yaml", help="Data config")
    parser.add_argument("--model-config", default="configs/model_xgb.yaml", help="Model config")
    parser.add_argument("--data-dir", default="data/processed/track_a", help="Processed data directory")
    parser.add_argument("--mlflow-experiment", default="track_a_xgb", help="MLflow experiment name")
    parser.add_argument("--run-name", default=None, help="MLflow run name")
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

        mlflow.log_params({
            **model_config.get('model', {}),
            'n_features': len(feature_cols),
            'n_train': len(X_train),
            'n_val': len(X_val),
            'n_test': len(X_test),
            'n_classes': len(np.unique(y_train)),
        })

        # Train model with eval_set for early stopping
        xgb_clf = XGBClassifier(**model_config.get('model', {}))
        xgb_clf.fit(
            X_train, y_train,
            feature_names=feature_cols,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        # Evaluate on validation
        y_val_pred = xgb_clf.predict(X_val)
        y_val_proba = xgb_clf.predict_proba(X_val)
        val_metrics = compute_all_metrics(y_val, y_val_pred, y_val_proba, class_names=['Low', 'Moderate', 'High'])

        logger.info(f"Validation Macro F1: {val_metrics['macro_f1']:.4f}")
        logger.info(f"Validation Balanced Acc: {val_metrics['balanced_accuracy']:.4f}")

        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, (int, float))})

        # Evaluate on test
        y_test_pred = xgb_clf.predict(X_test)
        y_test_proba = xgb_clf.predict_proba(X_test)
        test_metrics = compute_all_metrics(y_test, y_test_pred, y_test_proba, class_names=['Low', 'Moderate', 'High'])

        logger.info(f"Test Macro F1: {test_metrics['macro_f1']:.4f}")
        logger.info(f"Test Balanced Acc: {test_metrics['balanced_accuracy']:.4f}")

        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))})

        # Confusion matrix
        cm_df = confusion_matrix_df(y_test, y_test_pred, class_names=['Low', 'Moderate', 'High'], normalize='true')
        logger.info(f"\nConfusion Matrix:\n{cm_df}")

        # Feature importance (gain)
        fi = xgb_clf.get_feature_importance(top_k=20, importance_type='gain', as_dataframe=True)
        logger.info(f"\nTop 20 Features (gain):\n{fi}")

        fi_path = Path("models") / f"xgb_feature_importance_{run_id}.csv"
        fi_path.parent.mkdir(parents=True, exist_ok=True)
        fi.to_csv(fi_path, index=False)
        mlflow.log_artifact(str(fi_path))

        # All importance types
        all_imp = xgb_clf.get_all_importance_types()
        for imp_type, imp_values in all_imp.items():
            imp_df = pd.DataFrame({
                'feature': feature_cols,
                'importance': imp_values,
            }).sort_values('importance', ascending=False).head(20)
            imp_df.to_csv(Path("models") / f"xgb_feature_importance_{imp_type}_{run_id}.csv", index=False)

        # Save model
        model_path = Path("models") / f"xgb_model_{run_id}.joblib"
        xgb_clf.save(model_path)
        mlflow.log_artifact(str(model_path))

        # Spatial-temporal CV
        cv_config = data_config.get('cv', {})
        if cv_config.get('strategy') == 'spatial_temporal':
            logger.info("Running spatial-temporal CV...")
            X_full = np.vstack([X_train, X_val])
            y_full = np.concatenate([y_train, y_val])
            groups_full = np.concatenate([groups_train, groups_val]) if groups_train is not None else None
            dates_full = np.concatenate([dates_train, dates_val]) if dates_train is not None else None

            if groups_full is not None and dates_full is not None:
                cv = SpatialTemporalCV(
                    n_spatial_splits=cv_config.get('n_splits', 5),
                    n_temporal_splits=2,
                    temporal_gap=1,
                )

                cv_scores = []
                for fold, (train_idx, test_idx) in enumerate(cv.split(X_full, y_full, spatial_groups=groups_full, temporal_dates=dates_full)):
                    X_cv_train, X_cv_test = X_full[train_idx], X_full[test_idx]
                    y_cv_train, y_cv_test = y_full[train_idx], y_full[test_idx]

                    cv_xgb = XGBClassifier(**model_config.get('model', {}))
                    cv_xgb.fit(X_cv_train, y_cv_train, feature_names=feature_cols)
                    y_cv_pred = cv_xgb.predict(X_cv_test)

                    cv_metrics = compute_all_metrics(y_cv_test, y_cv_pred, class_names=['Low', 'Moderate', 'High'])
                    cv_scores.append(cv_metrics['macro_f1'])
                    logger.info(f"  Fold {fold}: Macro F1 = {cv_metrics['macro_f1']:.4f}")

                logger.info(f"CV Macro F1: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores)*2:.4f})")
                mlflow.log_metric("cv_macro_f1_mean", np.mean(cv_scores))
                mlflow.log_metric("cv_macro_f1_std", np.std(cv_scores))

        # Log feature columns
        feature_cols_path = Path("models") / f"feature_columns_{run_id}.txt"
        feature_cols_path.write_text("\n".join(feature_cols))
        mlflow.log_artifact(str(feature_cols_path))

        logger.success(f"Training complete! Run ID: {run_id}")


if __name__ == "__main__":
    main()