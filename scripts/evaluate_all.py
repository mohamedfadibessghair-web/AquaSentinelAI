#!/usr/bin/env python
"""
Evaluate and compare all models (Track A: RF, XGB, CNN; Track B: IsoForest, AE).

Usage:
    python scripts/evaluate_all.py --config configs/track_a.yaml --models-dir models/
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import joblib
import torch
import mlflow
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.ml import RFClassifier, XGBClassifier
from models.dl import SpectralCNN1D, TinyCNN2D
from models.dl.lightning_module import LitClassifier
from models.anomaly import IsoForestDetector, ShallowAutoencoderDetector
from evaluation import compute_all_metrics
from evaluation.metrics import confusion_matrix_df
from evaluation.xai import compute_shap_values, get_shap_feature_importance


def setup_logging():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_test_data(data_dir: str) -> tuple:
    """Load test data."""
    data_dir = Path(data_dir)
    test_df = pd.read_parquet(data_dir / "test.parquet")
    return test_df


def prepare_test_data(df: pd.DataFrame) -> tuple:
    """Prepare test features."""
    exclude_cols = ['label', 'lake_id', 'h3_cell_id', 'group', 'acquisition_date', 'date']
    meta_cols = [c for c in df.columns if c.startswith('meta_')]
    exclude_cols.extend(meta_cols)

    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df[feature_cols].values
    y = df['label'].values if 'label' in df.columns else None

    # Handle NaN
    if np.isnan(X).any():
        col_medians = np.nanmedian(X, axis=0)
        for i in range(X.shape[1]):
            nan_mask = np.isnan(X[:, i])
            X[nan_mask, i] = col_medians[i]

    return X, y, feature_cols


def load_ml_model(model_path: Path):
    """Load ML model (RF or XGB)."""
    model = joblib.load(model_path)
    return model


def load_cnn_model(model_path: Path, device: str = 'cpu'):
    """Load CNN model."""
    checkpoint = torch.load(model_path, map_location=device)
    model_name = checkpoint['model_name']
    model_config = checkpoint['model_config']
    feature_cols = checkpoint['feature_cols']
    n_classes = checkpoint['n_classes']

    if model_name == 'spectral_cnn':
        from models.dl import SpectralCNN1D
        model = SpectralCNN1D(n_classes=n_classes, **{k: v for k, v in model_config.items() if k != 'name'})
    elif model_name == 'tiny_cnn_2d':
        from models.dl import TinyCNN2D
        model = TinyCNN2D(n_classes=n_classes, **{k: v for k, v in model_config.items() if k != 'name'})
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    return model, feature_cols


def evaluate_ml_model(model, X_test, y_test, feature_cols, model_name):
    """Evaluate ML model (RF/XGB)."""
    logger.info(f"Evaluating {model_name}...")

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    metrics = compute_all_metrics(y_test, y_pred, y_proba, class_names=['Low', 'Moderate', 'High'])

    logger.info(f"  Macro F1: {metrics['macro_f1']:.4f}")
    logger.info(f"  Balanced Acc: {metrics['balanced_accuracy']:.4f}")
    logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")

    # Feature importance
    if hasattr(model, 'get_feature_importance'):
        fi = model.get_feature_importance(top_k=20, as_dataframe=True)
    else:
        fi = None

    return {
        'model': model_name,
        'metrics': metrics,
        'predictions': y_pred,
        'probabilities': y_proba,
        'feature_importance': fi,
    }


def evaluate_cnn_model(model, X_test, y_test, feature_cols, device='cpu'):
    """Evaluate CNN model."""
    logger.info(f"Evaluating CNN...")

    model.eval()
    X_tensor = torch.FloatTensor(X_test).to(device)

    all_preds = []
    all_probs = []

    with torch.no_grad():
        batch_size = 32
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i+batch_size]
            logits = model(batch)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    metrics = compute_all_metrics(y_test, all_preds, all_probs, class_names=['Low', 'Moderate', 'High'])

    logger.info(f"  Macro F1: {metrics['macro_f1']:.4f}")
    logger.info(f"  Balanced Acc: {metrics['balanced_accuracy']:.4f}")
    logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")

    return {
        'model': 'CNN',
        'metrics': metrics,
        'predictions': all_preds,
        'probabilities': all_probs,
        'feature_importance': None,  # Would need SHAP
    }


def evaluate_anomaly_model(detector, X_test, feature_cols, model_name):
    """Evaluate anomaly detector."""
    logger.info(f"Evaluating {model_name}...")

    scores = detector.score_samples(X_test)
    preds = detector.predict(X_test)

    stats = {
        'mean_score': float(np.mean(scores)),
        'std_score': float(np.std(scores)),
        'anomaly_rate': float(preds.mean()),
    }

    logger.info(f"  Anomaly rate: {stats['anomaly_rate']:.1%}")
    logger.info(f"  Mean score: {stats['mean_score']:.4f}")

    return {
        'model': model_name,
        'metrics': stats,
        'scores': scores,
        'predictions': preds,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate all models")
    parser.add_argument("--config", default="configs/track_a.yaml", help="Data config")
    parser.add_argument("--models-dir", default="models", help="Models directory")
    parser.add_argument("--data-dir", default="data/processed/track_a", help="Test data directory")
    parser.add_argument("--output", default="results/leaderboard.csv", help="Output leaderboard CSV")
    args = parser.parse_args()

    setup_logging()
    data_config = load_config(args.config)

    models_dir = Path(args.models_dir)
    data_dir = Path(args.data_dir)

    # Load test data
    test_df = load_test_data(str(data_dir))
    X_test, y_test, feature_cols = prepare_test_data(test_df)

    logger.info(f"Test data: {X_test.shape}, Labels: {y_test.shape}")

    results = []

    # ============ ML MODELS ============
    for model_file in models_dir.glob("*rf*.joblib"):
        if 'isoforest' not in str(model_file):
            model = load_ml_model(model_file)
            result = evaluate_ml_model(model, X_test, y_test, feature_cols, "Random Forest")
            results.append(result)

    for model_file in models_dir.glob("*xgb*.joblib"):
        if 'isoforest' not in str(model_file):
            model = load_ml_model(model_file)
            result = evaluate_ml_model(model, X_test, y_test, feature_cols, "XGBoost")
            results.append(result)

    # ============ CNN MODELS ============
    for model_file in models_dir.glob("*cnn*.pt"):
        model, feat_cols = load_cnn_model(model_file)
        result = evaluate_cnn_model(model, X_test, y_test, feat_cols)
        results.append(result)

    # ============ BUILD LEADERBOARD ============
    leaderboard_rows = []
    for r in results:
        if 'metrics' in r and 'macro_f1' in r['metrics']:
            row = {
                'Model': r['model'],
                'Macro F1': r['metrics']['macro_f1'],
                'Balanced Accuracy': r['metrics']['balanced_accuracy'],
                'Accuracy': r['metrics']['accuracy'],
                'Macro Precision': r['metrics'].get('macro_precision', np.nan),
                'Macro Recall': r['metrics'].get('macro_recall', np.nan),
                'Cohen Kappa': r['metrics'].get('cohen_kappa', np.nan),
            }
            if 'roc_auc_ovr' in r['metrics']:
                row['ROC AUC OVR'] = r['metrics']['roc_auc_ovr']
            leaderboard_rows.append(row)

    leaderboard = pd.DataFrame(leaderboard_rows)
    leaderboard = leaderboard.sort_values('Macro F1', ascending=False).reset_index(drop=True)

    print("\n" + "=" * 80)
    print("LEADERBOARD - TRACK A (Supervised Classification)")
    print("=" * 80)
    print(leaderboard.to_string(index=False))

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(output_path, index=False)
    logger.info(f"Leaderboard saved to {output_path}")

    # ============ FEATURE IMPORTANCE COMPARISON ============
    print("\n" + "=" * 80)
    print("FEATURE IMPORTANCE COMPARISON")
    print("=" * 80)

    for r in results:
        if r['feature_importance'] is not None:
            fi = r['feature_importance'].head(10)
            print(f"\n{r['model']} Top 10:")
            print(fi.to_string(index=False))

    logger.success("Evaluation complete!")


if __name__ == "__main__":
    main()