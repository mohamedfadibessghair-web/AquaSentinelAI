"""Feature engineering module for AquaSentinel AI."""

from .spectral import (
    extract_spectral_stats,
    compute_band_ratios,
    compute_spectral_derivatives,
    spectral_curve_features,
)
from .temporal import (
    extract_temporal_features,
    compute_trend,
    compute_seasonality,
    temporal_aggregations,
)
from .spatial import (
    compute_texture_features,
    compute_morphological_features,
)
from .builder import FeatureBuilder, build_feature_matrix

__all__ = [
    "extract_spectral_stats",
    "compute_band_ratios",
    "compute_spectral_derivatives",
    "spectral_curve_features",
    "extract_temporal_features",
    "compute_trend",
    "compute_seasonality",
    "temporal_aggregations",
    "compute_texture_features",
    "compute_morphological_features",
    "FeatureBuilder",
    "build_feature_matrix",
]