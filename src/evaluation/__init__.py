"""Evaluation module for model assessment and explainability."""

from .metrics import (
    compute_all_metrics,
    classification_metrics,
    balanced_accuracy,
    macro_f1,
    confusion_matrix_df,
)
from .cv_splitters import (
    SpatialGroupKFold,
    TemporalSplit,
    SpatialTemporalCV,
    GroupTimeSeriesSplit,
)
from .xai import (
    compute_shap_values,
    plot_shap_summary,
    compute_gradcam,
    explain_model_predictions,
)

__all__ = [
    "compute_all_metrics",
    "classification_metrics",
    "balanced_accuracy",
    "macro_f1",
    "confusion_matrix_df",
    "SpatialGroupKFold",
    "TemporalSplit",
    "SpatialTemporalCV",
    "GroupTimeSeriesSplit",
    "compute_shap_values",
    "plot_shap_summary",
    "compute_gradcam",
    "explain_model_predictions",
]