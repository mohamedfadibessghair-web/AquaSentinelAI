"""Calibration and validation utilities for Sentinel-2 L2A data."""

import numpy as np
import xarray as xr
from loguru import logger


# Sentinel-2 L2A scaling factors (from ESA documentation)
# L2A products are already Bottom-of-Atmosphere (BOA) reflectance in DN
# Physical reflectance = DN / 10000
S2_L2A_SCALE_FACTOR = 10000.0
S2_L2A_OFFSET = 0.0

# Valid reflectance range for L2A
REFLECTANCE_MIN = 0.0
REFLECTANCE_MAX = 1.0  # Can exceed 1.0 for bright targets (specular, clouds)


def validate_l2a(da: xr.DataArray, band_name: str = "") -> dict:
    """
    Validate Sentinel-2 L2A data array.

    Checks:
    - Data type (should be uint16 for DN)
    - Value range (0-65535 for DN, 0-1+ for reflectance)
    - Presence of fill values / NaN
    - Basic statistics

    Returns dict with validation results.
    """
    results = {
        "band": band_name,
        "shape": da.shape,
        "dtype": str(da.dtype),
        "has_nan": bool(np.isnan(da.values).any()) if hasattr(da, 'values') else False,
        "min": float(np.nanmin(da.values)) if hasattr(da, 'values') else None,
        "max": float(np.nanmax(da.values)) if hasattr(da, 'values') else None,
        "mean": float(np.nanmean(da.values)) if hasattr(da, 'values') else None,
        "std": float(np.nanstd(da.values)) if hasattr(da, 'values') else None,
        "is_likely_dn": False,
        "is_likely_reflectance": False,
        "warnings": [],
    }

    vals = da.values if hasattr(da, 'values') else da
    vals = vals[~np.isnan(vals)] if np.isnan(vals).any() else vals

    if len(vals) == 0:
        results["warnings"].append("All values are NaN")
        return results

    vmin, vmax = np.nanmin(vals), np.nanmax(vals)

    # Check if values look like DN (0-10000 typical, up to ~65535)
    if vmin >= 0 and vmax <= 65535 and vmax > 2000:
        results["is_likely_dn"] = True
        if vmax > 10000:
            results["warnings"].append(f"Max DN value {vmax:.0f} > 10000 (possible bright target or scaling issue)")

    # Check if values look like reflectance (0-1 typical)
    if vmin >= -0.1 and vmax <= 2.0:
        results["is_likely_reflectance"] = True
        if vmax > 1.5:
            results["warnings"].append(f"Max reflectance {vmax:.3f} > 1.5 (possible specular reflection or clouds)")

    # Check for suspicious patterns
    if vmin < -1000:
        results["warnings"].append(f"Negative values below -1000 detected (min={vmin:.0f})")

    if np.nanstd(vals) < 1e-6:
        results["warnings"].append("Near-zero standard deviation (constant image?)")

    logger.debug(f"Validation {band_name}: DN={results['is_likely_dn']}, Refl={results['is_likely_reflectance']}, range=[{vmin:.1f}, {vmax:.1f}]")

    return results


def dn_to_reflectance(da: xr.DataArray, scale_factor: float = S2_L2A_SCALE_FACTOR,
                      offset: float = S2_L2A_OFFSET) -> xr.DataArray:
    """
    Convert Sentinel-2 L2A Digital Numbers (DN) to physical reflectance.

    L2A products: reflectance = (DN + offset) / scale_factor
    Standard: offset=0, scale_factor=10000

    Args:
        da: Input DataArray with DN values (typically uint16)
        scale_factor: Scaling factor (default 10000)
        offset: Offset (default 0)

    Returns:
        DataArray with reflectance values (float32), same coordinates/attributes
    """
    # Convert to float32 to avoid overflow/precision issues
    da_float = da.astype(np.float32)

    # Apply scaling
    reflectance = (da_float + offset) / scale_factor

    # Preserve coordinates and attributes
    reflectance.attrs = da.attrs.copy()
    reflectance.attrs.update({
        "units": "reflectance",
        "scale_factor": scale_factor,
        "offset": offset,
        "conversion": f"(DN + {offset}) / {scale_factor}",
    })

    # Clip to reasonable range (optional, but helps catch errors)
    # reflectance = reflectance.clip(REFLECTANCE_MIN, REFLECTANCE_MAX * 2)

    return reflectance


def reflectance_to_dn(da: xr.DataArray, scale_factor: float = S2_L2A_SCALE_FACTOR,
                      offset: float = S2_L2A_OFFSET) -> xr.DataArray:
    """Convert reflectance back to DN (for storage)."""
    dn = (da * scale_factor) - offset
    dn = dn.astype(np.uint16)
    dn.attrs = da.attrs.copy()
    dn.attrs.update({"units": "DN", "scale_factor": scale_factor, "offset": offset})
    return dn


def apply_scl_mask(da: xr.DataArray, scl: xr.DataArray,
                   valid_classes: list = None,
                   invalid_classes: list = None) -> xr.DataArray:
    """
    Apply Scene Classification Layer (SCL) mask to data array.

    SCL classes (ESA Sen2Cor):
    0: NO_DATA
    1: SATURATED_OR_DEFECTIVE
    2: DARK_AREA_PIXELS
    3: CLOUD_SHADOWS
    4: VEGETATION
    5: NOT_VEGETATED
    6: WATER
    7: UNCLASSIFIED
    8: CLOUD_MEDIUM_PROBABILITY
    9: CLOUD_HIGH_PROBABILITY
    10: THIN_CIRRUS
    11: SNOW

    Args:
        da: Data array to mask
        scl: SCL data array (same spatial dims)
        valid_classes: Keep only these classes (whitelist)
        invalid_classes: Mask out these classes (blacklist)

    Returns:
        Masked data array (invalid pixels set to NaN)
    """
    if valid_classes is not None and invalid_classes is not None:
        raise ValueError("Specify either valid_classes OR invalid_classes, not both")

    scl_vals = scl.values if hasattr(scl, 'values') else scl

    if valid_classes is not None:
        mask = np.isin(scl_vals, valid_classes)
    elif invalid_classes is not None:
        mask = ~np.isin(scl_vals, invalid_classes)
    else:
        # Default: mask clouds, shadows, snow, defective, no_data
        default_invalid = [0, 1, 3, 8, 9, 10, 11]
        mask = ~np.isin(scl_vals, default_invalid)

    # Apply mask
    da_masked = da.copy()
    da_masked.values[~mask] = np.nan

    return da_masked


def auto_detect_scaling(da: xr.DataArray) -> dict:
    """
    Auto-detect if data is in DN or reflectance scale.

    Returns dict with detected scale and recommended conversion.
    """
    vals = da.values if hasattr(da, 'values') else da
    vals = vals[~np.isnan(vals)] if np.isnan(vals).any() else vals

    if len(vals) == 0:
        return {"scale": "unknown", "confidence": 0.0}

    vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    vmean = np.nanmean(vals)

    # Heuristics
    if vmax > 2000:  # Clearly DN range
        return {"scale": "DN", "confidence": 0.95, "recommended": "dn_to_reflectance"}
    elif vmax <= 1.5 and vmin >= -0.1:  # Reflectance range
        return {"scale": "reflectance", "confidence": 0.9, "recommended": "none"}
    elif vmax <= 10000 and vmin >= 0:  # Could be either
        # Check mean - typical reflectance mean ~0.1-0.3, DN mean ~1000-3000
        if vmean < 100:
            return {"scale": "reflectance", "confidence": 0.7, "recommended": "none"}
        else:
            return {"scale": "DN", "confidence": 0.7, "recommended": "dn_to_reflectance"}
    else:
        return {"scale": "unknown", "confidence": 0.3, "recommended": "manual_check"}


if __name__ == "__main__":
    # Quick test
    import xarray as xr
    import numpy as np

    # Simulate DN data
    dn_data = np.random.randint(0, 10000, (100, 100), dtype=np.uint16)
    da_dn = xr.DataArray(dn_data, dims=['y', 'x'], name='B04')

    print("Testing DN validation:")
    print(validate_l2a(da_dn, 'B04'))

    print("\nTesting DN to reflectance:")
    da_refl = dn_to_reflectance(da_dn)
    print(validate_l2a(da_refl, 'B04'))

    print("\nAuto-detect:")
    print(auto_detect_scaling(da_dn))
    print(auto_detect_scaling(da_refl))