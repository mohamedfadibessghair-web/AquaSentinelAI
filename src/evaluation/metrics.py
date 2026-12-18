"""Metrics for classification and anomaly detection evaluation."""

import numpy as np
import pandas as pd
from loguru import logger
from typing import Dict, List, Optional, Tuple, Union, Any
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    cohen_kappa_score,
    matthews_corrcoef,
)
from scipy.stats import entropy


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Balanced accuracy score."""
    return balanced_accuracy_score(y_true, y_pred)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro F1 score."""
    return f1_score(y_true, y_pred, average='macro')


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None,
    labels: List = None,
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (n_samples, n_classes)
        labels: Class labels

    Returns:
        Dict of metrics
    """
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    metrics = {}

    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
    metrics['macro_precision'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['macro_recall'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['macro_f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['weighted_f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    # Per-class metrics
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0, labels=labels)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0, labels=labels)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0, labels=labels)

    for i, label in enumerate(labels):
        metrics[f'precision_{label}'] = precision_per_class[i]
        metrics[f'recall_{label}'] = recall_per_class[i]
        metrics[f'f1_{label}'] = f1_per_class[i]

    # Cohen's Kappa
    metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred)

    # Matthews Correlation Coefficient
    metrics['matthews_corrcoef'] = matthews_corrcoef(y_true, y_pred)

    # Probabilistic metrics (if probabilities provided)
    if y_proba is not None:
        try:
            # ROC AUC (one-vs-rest for multiclass)
            metrics['roc_auc_ovr'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro')
            metrics['roc_auc_ovo'] = roc_auc_score(y_true, y_proba, multi_class='ovo', average='macro')

            # Average Precision (one-vs-rest)
            metrics['avg_precision_ovr'] = average_precision_score(y_true, y_proba, average='macro')
        except Exception as e:
            logger.warning(f"Probabilistic metrics failed: {e}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics['confusion_matrix'] = cm.tolist()

    return metrics


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None,
    class_names: List[str] = None,
) -> Dict[str, Any]:
    """
    Compute all metrics and return structured dictionary.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional)
        class_names: Names of classes

    Returns:
        Structured metrics dictionary
    """
    metrics = classification_metrics(y_true, y_pred, y_proba)

    # Add class names if provided
    if class_names:
        metrics['class_names'] = class_names

    # Classification report as string
    try:
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
        metrics['classification_report'] = report
    except Exception as e:
        logger.warning(f"Classification report failed: {e}")

    return metrics


def confusion_matrix_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = None,
    normalize: str = None,  # 'true', 'pred', 'all'
) -> pd.DataFrame:
    """
    Create confusion matrix as DataFrame.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Class names for index/columns
        normalize: Normalization mode

    Returns:
        Confusion matrix DataFrame
    """
    cm = confusion_matrix(y_true, y_pred, normalize=normalize)

    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    df = pd.DataFrame(cm, index=class_names, columns=class_names)
    df.index.name = 'True'
    df.columns.name = 'Predicted'

    return df


def print_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = None,
    normalize: str = 'true',
):
    """Print formatted confusion matrix."""
    df = confusion_matrix_df(y_true, y_pred, class_names, normalize)

    print(f"\nConfusion Matrix ({normalize if normalize else 'counts'}):")
    print(df.to_string(float_format=lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)))

    # Per-class accuracy
    if normalize == 'true':
        print("\nPer-class Recall:")
        for cls in df.index:
            print(f"  {cls}: {df.loc[cls, cls]:.3f}")


def prediction_entropy(y_proba: np.ndarray) -> np.ndarray:
    """Compute prediction entropy (uncertainty) for each sample."""
    return entropy(y_proba, axis=1)


def calibration_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
    class_idx: int = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute calibration curve for probabilistic predictions.

    Args:
        y_true: True labels (binary or one-hot)
        y_proba: Predicted probabilities
        n_bins: Number of bins
        class_idx: Class index for multiclass (if None, uses max prob class)

    Returns:
        (mean_predicted_prob, fraction_of_positives)
    """
    if class_idx is not None:
        probs = y_proba[:, class_idx]
        binary_true = (y_true == class_idx).astype(int)
    else:
        # Use predicted class
        pred_class = np.argmax(y_proba, axis=1)
        probs = y_proba[np.arange(len(y_true)), pred_class]
        binary_true = (y_true == pred_class).astype(int)

    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(probs, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    mean_probs = []
    frac_positives = []

    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            mean_probs.append(probs[mask].mean())
            frac_positives.append(binary_true[mask].mean())
        else:
            mean_probs.append(np.nan)
            frac_positives.append(np.nan)

    return np.array(mean_probs), np.array(frac_positives)


def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE)."""
    mean_probs, frac_positives = calibration_curve(y_true, y_proba, n_bins)
    valid = ~np.isnan(mean_probs)
    if not valid.any():
        return np.nan

    ece = np.mean(np.abs(mean_probs[valid] - frac_positives[valid]))
    return float(ece)


def brier_score(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> float:
    """Compute Brier score (mean squared error of probabilities)."""
    if y_proba.ndim == 2:
        # Multiclass - one-hot encode true
        n_classes = y_proba.shape[1]
        y_onehot = np.eye(n_classes)[y_true]
        return float(np.mean((y_proba - y_onehot) ** 2))
    else:
        return float(np.mean((y_proba - y_true) ** 2))


# ============================================================
# Anomaly Detection Metrics
# ============================================================

def anomaly_score_statistics(scores: np.ndarray) -> Dict[str, float]:
    """Compute statistics of anomaly scores."""
    valid = scores[~np.isnan(scores)]
    if len(valid) == 0:
        return {}

    return {
        'mean': float(np.mean(valid)),
        'std': float(np.std(valid)),
        'min': float(np.min(valid)),
        'max': float(np.max(valid)),
        'median': float(np.median(valid)),
        'q25': float(np.percentile(valid, 25)),
        'q75': float(np.percentile(valid, 75)),
        'q95': float(np.percentile(valid, 95)),
        'q99': float(np.percentile(valid, 99)),
        'skewness': float(stats.skew(valid)),
        'kurtosis': float(stats.kurtosis(valid)),
    }


def score_distribution_analysis(
    scores: np.ndarray,
    threshold: float = None,
    contamination: float = 0.05,
) -> Dict[str, Any]:
    """
    Analyze anomaly score distribution.

    Args:
        scores: Anomaly scores
        threshold: Explicit threshold (if None, use contamination quantile)
        contamination: Expected contamination fraction

    Returns:
        Dict with distribution analysis
    """
    valid = scores[~np.isnan(scores)]
    if len(valid) == 0:
        return {}

    if threshold is None:
        threshold = np.percentile(valid, 100 * (1 - contamination))

    n_anomalies = np.sum(valid > threshold)
    anomaly_fraction = n_anomalies / len(valid)

    # Fit mixture model (two Gaussians) if possible
    try:
        from sklearn.mixture import GaussianMixture
        gmm = GaussianMixture(n_components=2, random_state=42)
        gmm.fit(valid.reshape(-1, 1))
        means = gmm.means_.flatten()
        covars = gmm.covariances_.flatten()
        weights = gmm.weights_.flatten()

        # Identify anomaly component (higher mean)
        anomaly_comp = np.argmax(means)
        normal_comp = 1 - anomaly_comp
    except:
        anomaly_comp = None
        normal_comp = None
        means = covars = weights = None

    return {
        'threshold': float(threshold),
        'n_anomalies': int(n_anomalies),
        'anomaly_fraction': float(anomaly_fraction),
        'expected_contamination': contamination,
        'stats': anomaly_score_statistics(scores),
        'gmm': {
            'means': means.tolist() if means is not None else None,
            'covars': covars.tolist() if covars is not None else None,
            'weights': weights.tolist() if weights is not None else None,
            'anomaly_component': int(anomaly_comp) if anomaly_comp is not None else None,
        } if anomaly_comp is not None else None,
    }


def temporal_consistency(
    anomaly_maps: np.ndarray,
    timestamps: np.ndarray = None,
    min_persistence: int = 2,
) -> Dict[str, Any]:
    """
    Analyze temporal consistency of anomaly detections.

    Args:
        anomaly_maps: Binary anomaly maps (n_time, H, W) or (n_time, n_pixels)
        timestamps: Timestamps for each map
        min_persistence: Minimum consecutive detections

    Returns:
        Dict with temporal consistency metrics
    """
    # Ensure 3D: (n_time, n_pixels)
    if anomaly_maps.ndim == 4:
        anomaly_maps = anomaly_maps.reshape(anomaly_maps.shape[0], anomaly_maps.shape[1], -1)
    elif anomaly_maps.ndim == 2:
        anomaly_maps = anomaly_maps[:, np.newaxis, :]

    n_time, n_pixels = anomaly_maps.shape[0], anomaly_maps.shape[2]

    # Persistence per pixel
    max_persistence = np.zeros(n_pixels)
    total_anomaly_time = np.zeros(n_pixels)

    for p in range(n_pixels):
        series = anomaly_maps[:, 0, p] if anomaly_maps.ndim == 3 else anomaly_maps[:, p]
        current = 0
        for val in series:
            if val:
                current += 1
                max_persistence[p] = max(max_persistence[p], current)
            else:
                current = 0
        total_anomaly_time[p] = np.sum(series)

    # Pixels with persistent anomalies
    persistent_pixels = np.sum(max_persistence >= min_persistence)
    persistent_fraction = persistent_pixels / n_pixels

    # Temporal clustering
    anomaly_times = np.sum(anomaly_maps, axis=(1, 2)) if anomaly_maps.ndim == 3 else np.sum(anomaly_maps, axis=1)

    return {
        'max_persistence': max_persistence,
        'total_anomaly_time': total_anomaly_time,
        'persistent_pixels': int(persistent_pixels),
        'persistent_fraction': float(persistent_fraction),
        'min_persistence_threshold': min_persistence,
        'anomaly_count_per_time': anomaly_times.tolist(),
        'mean_persistence': float(np.mean(max_persistence)),
        'mean_anomaly_time': float(np.mean(total_anomaly_time)),
    }


def spatial_coherence(
    anomaly_map: np.ndarray,
    connectivity: int = 2,
) -> Dict[str, float]:
    """
    Analyze spatial coherence of anomaly map.

    Args:
        anomaly_map: 2D binary anomaly map
        connectivity: 1 (4-connected) or 2 (8-connected)

    Returns:
        Dict with spatial coherence metrics
    """
    from skimage.measure import label, regionprops

    if anomaly_map.ndim != 2:
        raise ValueError("anomaly_map must be 2D")

    labeled = label(anomaly_map, connectivity=connectivity)
    regions = regionprops(labeled)

    if not regions:
        return {
            'n_regions': 0,
            'total_area': 0,
            'mean_area': 0,
            'max_area': 0,
            'mean_eccentricity': 0,
            'largest_region_fraction': 0,
        }

    areas = [r.area for r in regions]
    eccentricities = [r.eccentricity for r in regions]
    total_area = np.sum(areas)

    return {
        'n_regions': len(regions),
        'total_area': int(total_area),
        'mean_area': float(np.mean(areas)),
        'max_area': int(np.max(areas)),
        'std_area': float(np.std(areas)),
        'mean_eccentricity': float(np.mean(eccentricities)),
        'largest_region_fraction': float(np.max(areas) / anomaly_map.size),
        'area_distribution': areas,
    }


if __name__ == "__main__":
    # Test
    np.random.seed(42)
    y_true = np.random.randint(0, 3, 1000)
    y_pred = np.random.randint(0, 3, 1000)
    y_proba = np.random.rand(1000, 3)
    y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)

    metrics = compute_all_metrics(y_true, y_pred, y_proba, class_names=['Low', 'Moderate', 'High'])
    print("Metrics:", {k: v for k, v in metrics.items() if not isinstance(v, (list, dict))})

    # Test anomaly metrics
    scores = np.random.exponential(1, 10000)
    analysis = score_distribution_analysis(scores)
    print("\nAnomaly analysis:", {k: v for k, v in analysis.items() if k != 'gmm'})