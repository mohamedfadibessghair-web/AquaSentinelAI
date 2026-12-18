#!/usr/bin/env python
"""
Train anomaly detection models for Track B (Ichkeul).

Usage:
    python scripts/train_anomaly.py --config configs/track_b.yaml --model-config configs/model_anomaly.yaml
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

from models.anomaly import IsoForestDetector, ShallowAutoencoderDetector
from evaluation import (
    anomaly_score_statistics,
    score_distribution_analysis,
    temporal_consistency,
    spatial_coherence,
)
from evaluation.metrics import confusion_matrix_df


def setup_logging():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_ichkeul_features(features_path: str) -> tuple:
    """Load Ichkeul features parquet."""
    df = pd.read_parquet(features_path)
    return df


def prepare_anomaly_data(df: pd.DataFrame, config: dict) -> tuple:
    """Prepare features for anomaly detection."""
    # Feature columns (exclude metadata)
    exclude_cols = ['time_idx', 'datetime', 'y_idx', 'x_idx', 'valid_mask', 'water_mask', 'cloud_mask']
    meta_cols = [c for c in df.columns if c.startswith('meta_')]
    exclude_cols.extend(meta_cols)

    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols].values
    ndci = df['NDCI'].values if 'NDCI' in df.columns else None

    # Handle NaN
    if np.isnan(X).any():
        logger.warning("NaN in features, filling with column medians")
        col_medians = np.nanmedian(X, axis=0)
        for i in range(X.shape[1]):
            nan_mask = np.isnan(X[:, i])
            X[nan_mask, i] = col_medians[i]

    logger.info(f"Features: {len(feature_cols)}, Samples: {len(X)}")
    return X, ndci, feature_cols


def train_isolation_forest(X: np.ndarray, feature_cols: list, config: dict, mlflow_exp: str, run_id: str):
    """Train and evaluate Isolation Forest."""
    iso_config = config['isolation_forest']

    logger.info("Training Isolation Forest...")
    detector = IsoForestDetector(**iso_config)
    detector.fit(X, feature_names=feature_cols)

    # Score all samples
    scores = detector.score_samples(X)
    preds = detector.predict(X)

    # Statistics
    stats = anomaly_score_statistics(scores)
    dist_analysis = score_distribution_analysis(scores, contamination=iso_config['contamination'])

    logger.info(f"Anomaly stats: mean={stats['mean']:.4f}, std={stats['std']:.4f}")
    logger.info(f"Anomalies detected: {preds.sum()}/{len(preds)} ({preds.mean()*100:.1f}%)")

    # Feature importance
    fi = detector.get_feature_importance(X, top_k=20, as_dataframe=True)
    logger.info(f"\nTop 20 Features (Isolation Forest):\n{fi}")

    # Save model
    model_path = Path("models") / f"isoforest_{run_id}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    detector.save(model_path)

    return detector, scores, preds, stats, dist_analysis, fi


def train_autoencoder(X: np.ndarray, feature_cols: list, ndci: np.ndarray, config: dict, mlflow_exp: str, run_id: str):
    """Train and evaluate Shallow Autoencoder."""
    ae_config = config['autoencoder']

    logger.info("Training Shallow Autoencoder...")
    detector = ShallowAutoencoderDetector(
        input_dim=X.shape[1],
        **{k: v for k, v in ae_config.items() if k != 'device'}
    )
    detector.device = ae_config.get('device', 'cpu')
    detector.fit(X, feature_names=feature_cols, ndci_scores=ndci)

    # Score all samples
    scores = detector.score_samples(X)
    preds = detector.predict(X)

    # Statistics
    stats = anomaly_score_statistics(scores)
    dist_analysis = score_distribution_analysis(scores, contamination=0.05)

    logger.info(f"Anomaly stats: mean={stats['mean']:.6f}, std={stats['std']:.6f}")
    logger.info(f"Anomalies detected: {preds.sum()}/{len(preds)} ({preds.mean()*100:.1f}%)")

    # Latent representations
    latent = detector.get_latent_representation(X)
    logger.info(f"Latent dimension: {latent.shape[1]}")

    # Save model
    model_path = Path("models") / f"autoencoder_{run_id}.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': detector.model_.state_dict(),
        'model_config': {
            'input_dim': detector.input_dim,
            'encoding_dims': detector.encoding_dims,
            'decoding_dims': detector.decoding_dims,
            'activation': detector.activation,
            'dropout': detector.dropout,
            'latent_activation': detector.latent_activation,
        },
        'threshold': detector.threshold_,
        'history': detector.history_,
        'feature_cols': feature_cols,
    }, model_path)

    return detector, scores, preds, stats, dist_analysis, latent


def main():
    parser = argparse.ArgumentParser(description="Train anomaly detection for Track B")
    parser.add_argument("--config", default="configs/track_b.yaml", help="Data config")
    parser.add_argument("--model-config", default="configs/model_anomaly.yaml", help="Model config")
    parser.add_argument("--features-path", default="data/processed/track_b/features.parquet", help="Features parquet")
    parser.add_argument("--mlflow-experiment", default="track_b_anomaly", help="MLflow experiment name")
    parser.add_argument("--run-name", default=None, help="MLflow run name")
    args = parser.parse_args()

    setup_logging()

    data_config = load_config(args.config)
    model_config = load_config(args.model_config)

    mlflow.set_experiment(args.mlflow_experiment)
    with mlflow.start_run(run_name=args.run_name) as run:
        run_id = run.info.run_id
        logger.info(f"MLflow run: {run_id}")

        # Load features
        features_path = Path(args.features_path)
        if not features_path.exists():
            logger.error(f"Features not found: {features_path}")
            logger.error("Run: python scripts/preprocess_track_b.py")
            sys.exit(1)

        df = load_ichkeul_features(str(features_path))
        logger.info(f"Loaded features: {df.shape}")

        X, ndci, feature_cols = prepare_anomaly_data(df, data_config)

        # MLflow logging
        mlflow.log_params({
            'n_samples': len(X),
            'n_features': len(feature_cols),
            'has_ndci': ndci is not None,
        })

        # ============ ISOLATION FOREST ============
        logger.info("=" * 50)
        logger.info("ISOLATION FOREST")
        logger.info("=" * 50)

        with mlflow.start_run(run_name=f"isoforest_{run_id}", nested=True) as nested_run:
            iso_detector, iso_scores, iso_preds, iso_stats, iso_dist, iso_fi = train_isolation_forest(
                X, feature_cols, model_config, args.mlflow_experiment, run_id
            )

            mlflow.log_metrics({
                'iso_mean_score': iso_stats['mean'],
                'iso_std_score': iso_stats['std'],
                'iso_anomaly_rate': iso_preds.mean(),
                'iso_threshold': iso_detector.threshold_,
            })
            mlflow.log_artifact(str(Path("models") / f"isoforest_{run_id}.joblib"))
            iso_fi.to_csv(Path("models") / f"isoforest_fi_{run_id}.csv", index=False)
            mlflow.log_artifact(str(Path("models") / f"isoforest_fi_{run_id}.csv"))

        # ============ AUTOENCODER ============
        logger.info("=" * 50)
        logger.info("SHALLOW AUTOENCODER")
        logger.info("=" * 50)

        with mlflow.start_run(run_name=f"autoencoder_{run_id}", nested=True) as nested_run:
            ae_detector, ae_scores, ae_preds, ae_stats, ae_dist, ae_latent = train_autoencoder(
                X, feature_cols, ndci=df['NDCI'].values if 'NDCI' in df.columns else None,
                config=model_config, mlflow_exp=args.mlflow_experiment, run_id=run_id
            )

            mlflow.log_metrics({
                'ae_mean_score': ae_stats['mean'],
                'ae_std_score': ae_stats['std'],
                'ae_anomaly_rate': ae_preds.mean(),
                'ae_threshold': ae_detector.threshold_,
            })
            mlflow.log_artifact(str(Path("models") / f"autoencoder_{run_id}.pt"))

        # ============ COMPARISON & TEMPORAL ANALYSIS ============
        logger.info("=" * 50)
        logger.info("TEMPORAL CONSISTENCY ANALYSIS")
        logger.info("=" * 50)

        # Reshape scores for temporal analysis (time, y, x)
        # This requires knowing the grid structure from the original data
        # For now, log summary statistics
        mlflow.log_metrics({
            'iso_anomaly_rate': float(iso_preds.mean()),
            'ae_anomaly_rate': float(ae_preds.mean()),
            'iso_mean_score': float(iso_scores.mean()),
            'ae_mean_score': float(ae_scores.mean()),
        })

        logger.success(f"Anomaly detection training complete! Run ID: {run_id}")


if __name__ == "__main__":
    main()