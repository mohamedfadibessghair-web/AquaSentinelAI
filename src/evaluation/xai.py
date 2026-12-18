"""Explainable AI utilities: SHAP, Grad-CAM, feature explanations."""

import numpy as np
import pandas as pd
from loguru import logger
from typing import Dict, List, Optional, Tuple, Union, Any
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed. Install with: pip install shap")

# PyTorch/Captum for Grad-CAM
try:
    import torch
    import torch.nn as nn
    from captum.attr import LayerGradCam, LayerAttribution
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False
    logger.warning("Captum not installed. Install with: pip install captum")


# ============================================================
# SHAP Explainability
# ============================================================

def compute_shap_values(
    model: Any,
    X: np.ndarray,
    feature_names: List[str] = None,
    model_type: str = 'tree',
    max_samples: int = 500,
    **kwargs,
) -> Dict[str, Any]:
    """
    Compute SHAP values for model predictions.

    Args:
        model: Trained model (sklearn, xgboost, or callable)
        X: Feature matrix (n_samples, n_features)
        feature_names: Feature names
        model_type: 'tree' (RF, XGB), 'linear', 'kernel', 'permutation'
        max_samples: Max samples for kernel/permutation explainers
        **kwargs: Additional SHAP arguments

    Returns:
        Dict with SHAP values, expected values, etc.
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP not available. Install with: pip install shap")

    if feature_names is None:
        feature_names = [f"f{i}" for i in range(X.shape[1])]

    # Subsample for speed
    if X.shape[0] > max_samples:
        idx = np.random.choice(X.shape[0], max_samples, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X

    logger.info(f"Computing SHAP values ({model_type}) for {X_sample.shape[0]} samples, {X_sample.shape[1]} features")

    try:
        if model_type == 'tree':
            # TreeExplainer for RF, XGBoost, LightGBM, CatBoost
            explainer = shap.TreeExplainer(model, **kwargs)
            shap_values = explainer.shap_values(X_sample)
            expected_value = explainer.expected_value

        elif model_type == 'linear':
            # LinearExplainer for linear models
            explainer = shap.LinearExplainer(model, X_sample, **kwargs)
            shap_values = explainer.shap_values(X_sample)
            expected_value = explainer.expected_value

        elif model_type == 'permutation':
            # PermutationExplainer (model-agnostic)
            explainer = shap.PermutationExplainer(model.predict, X_sample, **kwargs)
            shap_values = explainer.shap_values(X_sample)
            expected_value = explainer.expected_value

        elif model_type == 'kernel':
            # KernelExplainer (model-agnostic, slow)
            # Use smaller sample
            kernel_samples = min(100, X_sample.shape[0])
            idx = np.random.choice(X_sample.shape[0], kernel_samples, replace=False)
            X_kernel = X_sample[idx]
            explainer = shap.KernelExplainer(model.predict_proba, X_kernel, **kwargs)
            shap_values = explainer.shap_values(X_sample)
            expected_value = explainer.expected_value

        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        return {
            'shap_values': shap_values,
            'expected_value': expected_value,
            'X_sample': X_sample,
            'feature_names': feature_names,
            'explainer_type': model_type,
        }

    except Exception as e:
        logger.error(f"SHAP computation failed: {e}")
        raise


def compute_shap_interaction_values(
    model: Any,
    X: np.ndarray,
    feature_names: List[str] = None,
    max_samples: int = 200,
) -> Dict[str, Any]:
    """
    Compute SHAP interaction values (TreeExplainer only).

    Returns pairwise interaction effects.
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP not available")

    if X.shape[0] > max_samples:
        idx = np.random.choice(X.shape[0], max_samples, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X

    explainer = shap.TreeExplainer(model)
    shap_interaction = explainer.shap_interaction_values(X_sample)

    return {
        'interaction_values': shap_interaction,
        'X_sample': X_sample,
        'feature_names': feature_names,
    }


def get_shap_feature_importance(
    shap_result: Dict,
    top_k: int = 20,
) -> pd.DataFrame:
    """
    Compute mean absolute SHAP importance from SHAP result.

    Args:
        shap_result: Output from compute_shap_values
        top_k: Number of top features

    Returns:
        DataFrame with feature importance
    """
    shap_values = shap_result['shap_values']
    feature_names = shap_result['feature_names']

    # Handle multiclass (list of arrays)
    if isinstance(shap_values, list):
        # Average across classes
        mean_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    else:
        mean_shap = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': mean_shap,
    }).sort_values('mean_abs_shap', ascending=False).head(top_k)

    importance_df['rank'] = range(1, len(importance_df) + 1)
    return importance_df


def plot_shap_summary(
    shap_result: Dict,
    plot_type: str = 'bar',
    max_display: int = 20,
    show: bool = True,
    save_path: str = None,
):
    """
    Plot SHAP summary.

    Args:
        shap_result: Output from compute_shap_values
        plot_type: 'bar', 'beeswarm', 'violin', 'dot'
        max_display: Max features to display
        show: Show plot
        save_path: Save path
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP not available")

    shap_values = shap_result['shap_values']
    X_sample = shap_result['X_sample']
    feature_names = shap_result['feature_names']

    if isinstance(shap_values, list):
        # Multiclass - plot for each class
        n_classes = len(shap_values)
        for i in range(n_classes):
            plt.figure(figsize=(10, 6))
            shap.summary_plot(
                shap_values[i], X_sample,
                feature_names=feature_names,
                plot_type=plot_type,
                max_display=max_display,
                show=show,
            )
            if save_path:
                plt.savefig(f"{save_path}_class{i}.png", dpi=150, bbox_inches='tight')
            if not show:
                plt.close()
    else:
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values, X_sample,
            feature_names=feature_names,
            plot_type=plot_type,
            max_display=max_display,
            show=show,
        )
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        if not show:
            plt.close()


def plot_shap_dependence(
    shap_result: Dict,
    feature: str,
    interaction_feature: str = 'auto',
    show: bool = True,
    save_path: str = None,
):
    """Plot SHAP dependence plot for a feature."""
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP not available")

    shap_values = shap_result['shap_values']
    X_sample = shap_result['X_sample']
    feature_names = shap_result['feature_names']

    if isinstance(shap_values, list):
        shap_values = shap_values[0]  # First class

    feature_idx = feature_names.index(feature)

    shap.dependence_plot(
        feature_idx, shap_values, X_sample,
        feature_names=feature_names,
        interaction_index=interaction_feature,
        show=show,
    )

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    if not show:
        plt.close()


def plot_shap_waterfall(
    shap_result: Dict,
    sample_idx: int = 0,
    class_idx: int = 0,
    max_display: int = 15,
    show: bool = True,
    save_path: str = None,
):
    """Plot SHAP waterfall for a single prediction."""
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP not available")

    shap_values = shap_result['shap_values']
    X_sample = shap_result['X_sample']
    feature_names = shap_result['feature_names']
    expected_value = shap_result['expected_value']

    if isinstance(shap_values, list):
        sv = shap_values[class_idx][sample_idx]
        ev = expected_value[class_idx] if isinstance(expected_value, list) else expected_value
    else:
        sv = shap_values[sample_idx]
        ev = expected_value

    shap.waterfall_plot(
        shap.Explanation(values=sv, base_values=ev, data=X_sample[sample_idx], feature_names=feature_names),
        max_display=max_display,
        show=show,
    )

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    if not show:
        plt.close()


# ============================================================
# Grad-CAM (Deep Learning)
# ============================================================

def compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    target_class: int = None,
    guided: bool = False,
) -> np.ndarray:
    """
    Compute Grad-CAM attribution for a deep learning model.

    Args:
        model: PyTorch model in eval mode
        input_tensor: Input tensor (batch, channels, H, W) or (batch, channels, seq_len)
        target_layer: Target layer for Grad-CAM (usually last conv layer)
        target_class: Target class index (None = predicted class)
        guided: Use Guided Grad-CAM

    Returns:
        Attribution map (batch, H, W) or (batch, seq_len)
    """
    if not CAPTUM_AVAILABLE:
        raise ImportError("Captum not available. Install with: pip install captum")

    model.eval()

    # Determine target class
    with torch.no_grad():
        output = model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

    # Create Grad-CAM attribution
    if guided:
        from captum.attr import GuidedGradCam
        attr = GuidedGradCam(model, target_layer)
    else:
        attr = LayerGradCam(model, target_layer)

    # Compute attributions
    attributions = attr.attribute(input_tensor, target=target_class)

    # Interpolate to input size if needed
    if attributions.shape != input_tensor.shape:
        from captum.attr import LayerAttribution
        attributions = LayerAttribution.interpolate(attributions, input_tensor.shape[2:])

    return attributions.detach().cpu().numpy()


def compute_gradcam_batch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    target_layer: nn.Module,
    max_samples: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Grad-CAM for a batch of samples.

    Returns:
        (attributions, inputs, targets)
    """
    model.eval()
    attributions_list = []
    inputs_list = []
    targets_list = []

    count = 0
    for inputs, targets in dataloader:
        if count >= max_samples:
            break

        batch_attrs = compute_gradcam(model, inputs, target_layer)
        attributions_list.append(batch_attrs)
        inputs_list.append(inputs.detach().cpu().numpy())
        targets_list.append(targets.detach().cpu().numpy())

        count += inputs.shape[0]

    return (
        np.concatenate(attributions_list, axis=0),
        np.concatenate(inputs_list, axis=0),
        np.concatenate(targets_list, axis=0),
    )


def overlay_gradcam_on_input(
    input_image: np.ndarray,
    gradcam: np.ndarray,
    colormap: str = 'jet',
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on input image.

    Args:
        input_image: (H, W) or (H, W, 3) or (C, H, W)
        gradcam: (H, W) attribution map
        colormap: Matplotlib colormap
        alpha: Overlay transparency

    Returns:
        RGB overlay image
    """
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    # Normalize gradcam
    gradcam = (gradcam - gradcam.min()) / (gradcam.max() - gradcam.min() + 1e-10)

    # Apply colormap
    cmap = cm.get_cmap(colormap)
    heatmap = cmap(gradcam)[:, :, :3]  # RGB

    # Prepare input image
    if input_image.ndim == 3 and input_image.shape[0] in [1, 3]:
        # (C, H, W) -> (H, W, C)
        input_image = np.transpose(input_image, (1, 2, 0))
    elif input_image.ndim == 2:
        # Grayscale -> RGB
        input_image = np.stack([input_image] * 3, axis=-1)

    # Normalize input
    input_image = (input_image - input_image.min()) / (input_image.max() - input_image.min() + 1e-10)

    # Overlay
    overlay = (1 - alpha) * input_image + alpha * heatmap
    return np.clip(overlay, 0, 1)


# ============================================================
# Unified Model Explanation
# ============================================================

def explain_model_predictions(
    model: Any,
    X: np.ndarray,
    feature_names: List[str] = None,
    model_type: str = 'sklearn',
    target_class: int = None,
    target_layer: nn.Module = None,
) -> Dict[str, Any]:
    """
    Unified explanation function for any model type.

    Args:
        model: Trained model
        X: Input data
        feature_names: Feature names
        model_type: 'sklearn', 'xgboost', 'pytorch'
        target_class: Target class for DL
        target_layer: Target layer for Grad-CAM (DL)

    Returns:
        Dict with explanations
    """
    result = {'model_type': model_type}

    if model_type in ['sklearn', 'xgboost', 'tree']:
        # SHAP for tree-based models
        shap_result = compute_shap_values(model, X, feature_names, model_type='tree')
        result['shap'] = shap_result
        result['feature_importance'] = get_shap_feature_importance(shap_result)

    elif model_type == 'pytorch':
        # Grad-CAM for deep learning
        if target_layer is None:
            raise ValueError("target_layer required for PyTorch models")

        # Convert to tensor
        X_tensor = torch.FloatTensor(X)
        if X_tensor.ndim == 2:
            X_tensor = X_tensor.unsqueeze(1)  # Add channel dim for 1D-CNN

        gradcam = compute_gradcam(model, X_tensor, target_layer, target_class)
        result['gradcam'] = gradcam

        # Also try SHAP if model is wrapped properly
        try:
            shap_result = compute_shap_values(model, X, feature_names, model_type='permutation')
            result['shap'] = shap_result
        except:
            logger.warning("SHAP permutation explainer failed for PyTorch model")

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return result


def generate_model_report(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None,
    feature_names: List[str] = None,
    class_names: List[str] = None,
    shap_result: Dict = None,
    output_path: str = None,
) -> str:
    """
    Generate text report with model performance and explanations.

    Args:
        model: Trained model
        X_test: Test features
        y_test: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities
        feature_names: Feature names
        class_names: Class names
        shap_result: Pre-computed SHAP result
        output_path: Save path

    Returns:
        Report string
    """
    from .metrics import compute_all_metrics, confusion_matrix_df

    metrics = compute_all_metrics(y_test, y_pred, y_proba, class_names)
    cm_df = confusion_matrix_df(y_test, y_pred, class_names, normalize='true')

    report_lines = [
        "=" * 60,
        "MODEL EXPLANATION REPORT",
        "=" * 60,
        "",
        "PERFORMANCE METRICS:",
        f"  Accuracy: {metrics['accuracy']:.4f}",
        f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}",
        f"  Macro F1: {metrics['macro_f1']:.4f}",
        f"  Macro Precision: {metrics['macro_precision']:.4f}",
        f"  Macro Recall: {metrics['macro_recall']:.4f}",
        f"  Cohen's Kappa: {metrics['cohen_kappa']:.4f}",
        "",
        "PER-CLASS METRICS:",
    ]

    if class_names:
        for cls in class_names:
            report_lines.append(
                f"  {cls}: Precision={metrics.get(f'precision_{cls}', 0):.4f}, "
                f"Recall={metrics.get(f'recall_{cls}', 0):.4f}, "
                f"F1={metrics.get(f'f1_{cls}', 0):.4f}"
            )

    report_lines.extend([
        "",
        "CONFUSION MATRIX (normalized):",
        cm_df.to_string(float_format=lambda x: f"{x:.3f}"),
        "",
    ])

    if shap_result and 'shap' in shap_result:
        fi = get_shap_feature_importance(shap_result['shap'], top_k=10)
        report_lines.extend([
            "",
            "TOP 10 SHAP FEATURE IMPORTANCE:",
        ])
        for _, row in fi.iterrows():
            report_lines.append(f"  {row['rank']}. {row['feature']}: {row['mean_abs_shap']:.4f}")

    report = "\n".join(report_lines)

    if output_path:
        Path(output_path).write_text(report)
        logger.info(f"Report saved to {output_path}")

    return report


if __name__ == "__main__":
    # Test SHAP
    try:
        import shap
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.datasets import make_classification

        np.random.seed(42)
        X, y = make_classification(n_samples=500, n_features=10, n_classes=3, random_state=42)
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit(X, y)

        result = compute_shap_values(rf, X[:100], feature_names=[f"f{i}" for i in range(10)])
        print("SHAP computed:", result['shap_values'][0].shape if isinstance(result['shap_values'], list) else result['shap_values'].shape)

        fi = get_shap_feature_importance(result)
        print("Feature importance:")
        print(fi)
    except ImportError:
        print("SHAP not installed")