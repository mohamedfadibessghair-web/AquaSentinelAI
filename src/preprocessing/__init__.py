"""Preprocessing module for Sentinel-2 data."""

from .calibration import validate_l2a, dn_to_reflectance, auto_detect_scaling, reflectance_to_dn, apply_scl_mask
from .masking import cloud_mask, water_mask, valid_pixel_mask
from .resampling import resample_20m_to_10m, align_bands, tile_patches, stack_bands, get_band_resolution
from .indices import compute_all_indices, SPECTRAL_INDICES, DEFAULT_INDICES
from .pipeline import PreprocessingPipeline, PipelineConfig

__all__ = [
    "validate_l2a",
    "dn_to_reflectance",
    "auto_detect_scaling",
    "reflectance_to_dn",
    "apply_scl_mask",
    "cloud_mask",
    "water_mask",
    "valid_pixel_mask",
    "resample_20m_to_10m",
    "align_bands",
    "tile_patches",
    "stack_bands",
    "get_band_resolution",
    "compute_all_indices",
    "SPECTRAL_INDICES",
    "DEFAULT_INDICES",
    "PreprocessingPipeline",
    "PipelineConfig",
]