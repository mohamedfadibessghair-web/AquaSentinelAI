"""Main preprocessing pipeline for Sentinel-2 data.

Composes calibration, masking, resampling, and index computation
into a configurable, reproducible pipeline.
"""

import yaml
import numpy as np
import xarray as xr
from pathlib import Path
from loguru import logger
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, field

from .calibration import validate_l2a, dn_to_reflectance, auto_detect_scaling, apply_scl_mask
from .masking import cloud_mask, water_mask, valid_pixel_mask
from .resampling import align_bands, get_band_resolution, stack_bands
from .indices import compute_all_indices, DEFAULT_INDICES, SPECTRAL_INDICES


@dataclass
class PipelineConfig:
    """Configuration for preprocessing pipeline."""
    # Calibration
    auto_scale: bool = True
    scale_factor: float = 10000.0

    # Cloud masking
    cloud_classes: List[int] = field(default_factory=lambda: [3, 8, 9, 10, 11])
    include_shadows: bool = True
    include_cirrus: bool = True

    # Water masking
    mndwi_threshold: float = 0.0
    use_scl_water: bool = True
    scl_water_class: int = 6

    # Resampling
    target_resolution: int = 10
    reference_band: str = "B04"
    resampling_method: str = "bilinear"

    # Indices
    indices_list: List[str] = field(default_factory=lambda: DEFAULT_INDICES.copy())
    include_ratios: bool = False

    # Valid pixel mask
    require_water: bool = False  # If True, only water pixels are valid
    min_valid_fraction: float = 0.1

    # Output
    output_dtype: str = "float32"
    clip_reflectance: bool = True
    reflectance_max: float = 2.0


class PreprocessingPipeline:
    """
    Configurable preprocessing pipeline for Sentinel-2 L2A data.

    Steps:
    1. Load bands (external)
    2. Validate and auto-scale (DN -> reflectance)
    3. Cloud masking (SCL)
    4. Water masking (SCL + MNDWI)
    5. Resample all bands to common resolution
    6. Compute spectral indices
    7. Create valid pixel mask
    8. Optional: tiling for patch-based processing

    Usage:
        pipeline = PreprocessingPipeline(config)
        result = pipeline.run(band_dict)
    """

    def __init__(self, config: Union[PipelineConfig, Dict, str] = None):
        """
        Initialize pipeline.

        Args:
            config: PipelineConfig object, dict, or path to YAML config file
        """
        if isinstance(config, str):
            config = self._load_yaml(config)
        elif isinstance(config, dict):
            config = PipelineConfig(**config)
        elif config is None:
            config = PipelineConfig()

        self.config = config
        self.history = []  # Track processing steps

    def _load_yaml(self, path: str) -> PipelineConfig:
        with open(path, 'r') as f:
            cfg = yaml.safe_load(f)
        # Handle nested config structure
        if 'preprocessing' in cfg:
            cfg = cfg['preprocessing']
        return PipelineConfig(**cfg)

    def run(self, band_data: Dict[str, xr.DataArray],
            scl: xr.DataArray = None) -> Dict[str, xr.DataArray]:
        """
        Run full preprocessing pipeline.

        Args:
            band_data: Dict of band_name -> DataArray (raw DN or reflectance)
            scl: Scene Classification Layer DataArray (optional but recommended)

        Returns:
            Dict with processed bands, indices, and masks
        """
        self.history = []
        logger.info("Starting preprocessing pipeline...")

        # Step 1: Validate and calibrate
        band_data = self._calibrate_bands(band_data)

        # Step 2: Cloud mask (if SCL available)
        cloud_mask_da = None
        if scl is not None:
            cloud_mask_da = self._create_cloud_mask(scl)

        # Step 3: Water mask (need MNDWI - compute from bands)
        # We'll compute MNDWI early for water mask
        mndwi_da = self._compute_mndwi_early(band_data)
        water_mask_da = self._create_water_mask(scl, mndwi_da)

        # Step 4: Apply cloud mask to bands
        if cloud_mask_da is not None:
            band_data = self._apply_masks(band_data, cloud_mask_da, invert=True)

        # Step 5: Resample and align all bands
        band_data = self._align_bands(band_data)

        # Step 6: Compute all spectral indices
        indices = self._compute_indices(band_data)

        # Step 7: Create valid pixel mask
        valid_mask = self._create_valid_mask(scl, mndwi_da, cloud_mask_da, water_mask_da)

        # Step 8: Optional clipping
        if self.config.clip_reflectance:
            band_data = self._clip_reflectance(band_data)

        # Combine results
        result = {
            "bands": band_data,
            "indices": indices,
            "masks": {
                "cloud": cloud_mask_da,
                "water": water_mask_da,
                "valid": valid_mask,
            },
            "metadata": {
                "pipeline_config": self.config.__dict__,
                "history": self.history,
            }
        }

        logger.success(f"Pipeline complete. Output: {len(band_data)} bands, {len(indices)} indices")
        return result

    def _calibrate_bands(self, band_data: Dict[str, xr.DataArray]) -> Dict[str, xr.DataArray]:
        """Validate and convert DN to reflectance if needed."""
        logger.info("Step 1: Calibrating bands...")
        calibrated = {}

        for band_name, da in band_data.items():
            # Validate
            val_result = validate_l2a(da, band_name)
            self.history.append({"step": "validate", "band": band_name, **val_result})

            # Auto-detect scaling
            if self.config.auto_scale:
                scaling = auto_detect_scaling(da)
                self.history.append({"step": "auto_detect_scale", "band": band_name, **scaling})

                if scaling["recommended"] == "dn_to_reflectance":
                    logger.info(f"  {band_name}: Converting DN -> reflectance")
                    da = dn_to_reflectance(da, scale_factor=self.config.scale_factor)
                    self.history.append({"step": "convert_dn_to_reflectance", "band": band_name})

            calibrated[band_name] = da

        return calibrated

    def _create_cloud_mask(self, scl: xr.DataArray) -> xr.DataArray:
        """Create cloud mask from SCL."""
        logger.info("Step 2: Creating cloud mask...")
        cm = cloud_mask(
            scl,
            cloud_classes=self.config.cloud_classes,
            include_shadows=self.config.include_shadows,
            include_cirrus=self.config.include_cirrus,
        )
        self.history.append({"step": "cloud_mask", "cloud_pixels": int(cm.sum().values)})
        return cm

    def _compute_mndwi_early(self, band_data: Dict[str, xr.DataArray]) -> xr.DataArray:
        """Compute MNDWI early for water masking (before alignment)."""
        # Need B03 and B11 at native resolution
        b03 = band_data.get("B03")
        if b03 is None:
            b03 = band_data.get("B3")
        b11 = band_data.get("B11")

        if b03 is not None and b11 is not None:
            from .indices import mndwi
            mndwi_da = mndwi({"B03": b03, "B11": b11})
            return mndwi_da
        return None

    def _create_water_mask(self, scl: xr.DataArray, mndwi: xr.DataArray) -> xr.DataArray:
        """Create water mask."""
        logger.info("Step 3: Creating water mask...")
        wm = water_mask(
            scl=scl,
            mndwi=mndwi,
            mndwi_threshold=self.config.mndwi_threshold,
            use_scl_water=self.config.use_scl_water,
            scl_water_class=self.config.scl_water_class,
        )
        self.history.append({"step": "water_mask", "water_pixels": int(wm.sum().values)})
        return wm

    def _apply_masks(self, band_data: Dict[str, xr.DataArray],
                     mask: xr.DataArray, invert: bool = False) -> Dict[str, xr.DataArray]:
        """Apply boolean mask to all bands."""
        if invert:
            mask_vals = ~mask.values
        else:
            mask_vals = mask.values

        masked = {}
        for band_name, da in band_data.items():
            da_masked = da.copy()
            da_masked.values[mask_vals] = np.nan
            masked[band_name] = da_masked
        return masked

    def _align_bands(self, band_data: Dict[str, xr.DataArray]) -> Dict[str, xr.DataArray]:
        """Resample and align all bands to common resolution."""
        logger.info("Step 4: Aligning bands...")
        aligned = align_bands(
            band_data,
            target_resolution=self.config.target_resolution,
            reference_band=self.config.reference_band,
        )
        self.history.append({
            "step": "align_bands",
            "target_resolution": self.config.target_resolution,
            "reference_band": self.config.reference_band,
            "bands": list(aligned.keys()),
        })
        return aligned

    def _compute_indices(self, band_data: Dict[str, xr.DataArray]) -> Dict[str, xr.DataArray]:
        """Compute spectral indices."""
        logger.info("Step 5: Computing spectral indices...")
        indices = compute_all_indices(
            band_data,
            indices_list=self.config.indices_list,
            include_ratios=self.config.include_ratios,
        )
        self.history.append({
            "step": "compute_indices",
            "indices": list(indices.keys()),
        })
        return indices

    def _create_valid_mask(self, scl: xr.DataArray, mndwi: xr.DataArray,
                           cloud_mask_da: xr.DataArray, water_mask_da: xr.DataArray) -> xr.DataArray:
        """Create combined valid pixel mask."""
        logger.info("Step 6: Creating valid pixel mask...")
        vm = valid_pixel_mask(
            scl=scl,
            mndwi=mndwi,
            cloud_classes=self.config.cloud_classes,
            mndwi_threshold=self.config.mndwi_threshold,
            require_water=self.config.require_water,
        )
        valid_count = int(vm.sum().values)
        total = vm.size
        self.history.append({
            "step": "valid_mask",
            "valid_pixels": valid_count,
            "total_pixels": int(total),
            "valid_fraction": valid_count / total,
        })

        if valid_count / total < self.config.min_valid_fraction:
            logger.warning(f"Low valid pixel fraction: {valid_count/total:.1%}")

        return vm

    def _clip_reflectance(self, band_data: Dict[str, xr.DataArray]) -> Dict[str, xr.DataArray]:
        """Clip reflectance to reasonable range."""
        max_val = self.config.reflectance_max
        clipped = {}
        for band_name, da in band_data.items():
            da_clipped = da.clip(0, max_val)
            clipped[band_name] = da_clipped
        return clipped

    def run_tiled(self, band_data: Dict[str, xr.DataArray],
                  scl: xr.DataArray = None,
                  patch_size: int = 64,
                  stride: int = 32) -> List[Dict]:
        """
        Run pipeline and extract patches for patch-based processing.

        Returns list of patch dicts with bands, indices, masks.
        """
        # Run full pipeline first
        result = self.run(band_data, scl)

        # Stack bands and indices for tiling
        from .resampling import tile_patches

        # Combine bands + indices into single DataArray for tiling
        all_layers = {**result["bands"], **result["indices"]}
        stacked = stack_bands(all_layers)

        # Valid mask for filtering patches
        valid_mask = result["masks"]["valid"]

        patches = tile_patches(
            stacked,
            patch_size=patch_size,
            stride=stride,
            min_valid_fraction=self.config.min_valid_fraction,
            valid_mask=valid_mask,
        )

        logger.info(f"Extracted {len(patches)} patches from tiled pipeline")
        return patches

    def save_config(self, path: str):
        """Save pipeline config to YAML."""
        with open(path, 'w') as f:
            yaml.dump(self.config.__dict__, f, default_flow_style=False)


def create_pipeline_from_config(config_path: str) -> PreprocessingPipeline:
    """Factory function to create pipeline from YAML config file."""
    return PreprocessingPipeline(config_path)


if __name__ == "__main__":
    import xarray as xr
    import numpy as np

    # Test pipeline with synthetic data
    shape = (200, 200)
    bands = {}
    for b in ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]:
        # Simulate DN data (0-10000)
        bands[b] = xr.DataArray(
            np.random.randint(0, 10000, shape, dtype=np.uint16),
            dims=['y', 'x'],
            name=b
        )

    # Simulate SCL
    scl_data = np.random.choice([0, 4, 6, 8, 9], shape, p=[0.05, 0.4, 0.3, 0.15, 0.1])
    scl = xr.DataArray(scl_data, dims=['y', 'x'], name='SCL')

    # Create and run pipeline
    config = PipelineConfig(
        indices_list=["NDCI", "FAI", "MNDWI", "NDVI"],
        target_resolution=10,
    )
    pipeline = PreprocessingPipeline(config)

    result = pipeline.run(bands, scl)

    print("\n=== PIPELINE RESULT ===")
    print(f"Bands: {list(result['bands'].keys())}")
    print(f"Indices: {list(result['indices'].keys())}")
    print(f"Masks: {list(result['masks'].keys())}")
    print(f"Valid pixels: {result['masks']['valid'].sum().values}/{result['masks']['valid'].size}")

    # Check NDCI range
    if 'NDCI' in result['indices']:
        ndci = result['indices']['NDCI']
        print(f"NDCI: mean={ndci.mean().values:.4f}, range=[{ndci.min().values:.4f}, {ndci.max().values:.4f}]")