"""Resampling and tiling utilities for Sentinel-2 multi-resolution bands."""

import numpy as np
import xarray as xr
import rioxarray as rxr
from loguru import logger
from typing import Dict, List, Tuple, Optional


# Sentinel-2 band resolutions
S2_BAND_RESOLUTION = {
    # 10m bands
    "B02": 10, "B03": 10, "B04": 10, "B08": 10,
    # 20m bands
    "B05": 20, "B06": 20, "B07": 20, "B8A": 20, "B11": 20, "B12": 20,
    # 60m bands
    "B01": 60, "B09": 60,
    # SCL is 20m (but often resampled to 10m or 60m)
    "SCL": 20,
    "WATER_MASK": 10,
}


def get_band_resolution(band_name: str) -> int:
    """Get native resolution of Sentinel-2 band in meters."""
    return S2_BAND_RESOLUTION.get(band_name.upper(), 10)


def resample_20m_to_10m(da_20m: xr.DataArray,
                        target_shape: Tuple[int, int] = None,
                        target_transform=None,
                        method: str = "bilinear") -> xr.DataArray:
    """
    Resample 20m band to 10m resolution.

    Args:
        da_20m: Input DataArray at 20m resolution
        target_shape: Target (height, width) at 10m
        target_transform: Target affine transform (rioxarray uses this)
        method: Resampling method ('bilinear', 'nearest', 'cubic', etc.)

    Returns:
        Resampled DataArray at 10m resolution
    """
    if target_shape is None and target_transform is None:
        # Double the dimensions
        h, w = da_20m.shape[-2:]
        target_shape = (h * 2, w * 2)

    # Use rioxarray for proper georeferenced resampling (only if CRS is set)
    has_rio = hasattr(da_20m, 'rio')
    has_crs = has_rio and getattr(da_20m.rio, 'crs', None) is not None
    if has_crs:
        da_10m = da_20m.rio.reproject(
            da_20m.rio.crs,
            shape=target_shape,
            transform=target_transform,
            resampling=method,
            nodata=np.nan,
        )
    else:
        # Fallback: simple interpolation without georeference
        from scipy.ndimage import zoom
        zoom_factor = 2.0
        data = da_20m.values
        if np.isnan(data).any():
            # Fill NaN for interpolation, then restore
            mask = np.isnan(data)
            data_filled = np.where(mask, 0, data)
            data_zoomed = zoom(data_filled, zoom_factor, order=1 if method == "bilinear" else 0)
            mask_zoomed = zoom(mask.astype(float), zoom_factor, order=0) > 0.5
            data_zoomed[mask_zoomed] = np.nan
        else:
            data_zoomed = zoom(data, zoom_factor, order=1 if method == "bilinear" else 0)

        da_10m = xr.DataArray(
            data_zoomed,
            dims=da_20m.dims,
            coords={k: v for k, v in da_20m.coords.items() if k not in ['x', 'y']},
            name=da_20m.name,
            attrs=da_20m.attrs,
        )

    logger.debug(f"Resampled {da_20m.name}: {da_20m.shape} -> {da_10m.shape} ({method})")
    return da_10m


def align_bands(band_arrays: Dict[str, xr.DataArray],
                target_resolution: int = 10,
                reference_band: str = "B04") -> Dict[str, xr.DataArray]:
    """
    Align all bands to common resolution and grid.

    Args:
        band_arrays: Dict of band_name -> DataArray
        target_resolution: Target resolution in meters (10 or 20)
        reference_band: Band to use as reference grid

    Returns:
        Dict of aligned DataArrays
    """
    if reference_band not in band_arrays:
        # Find first 10m band
        for b in ["B02", "B03", "B04", "B08"]:
            if b in band_arrays:
                reference_band = b
                break

    ref_da = band_arrays[reference_band]
    ref_shape = ref_da.shape[-2:]
    ref_transform = ref_da.rio.transform() if hasattr(ref_da, 'rio') else None
    ref_crs = ref_da.rio.crs if hasattr(ref_da, 'rio') else None

    logger.info(f"Aligning bands to {reference_band} grid: {ref_shape} @ {target_resolution}m")

    aligned = {}
    for band_name, da in band_arrays.items():
        native_res = get_band_resolution(band_name)

        if native_res == target_resolution:
            # Same resolution - just ensure same grid
            if da.shape[-2:] == ref_shape:
                aligned[band_name] = da
            else:
                # Reproject to match reference
                if hasattr(da, 'rio') and ref_transform is not None:
                    aligned[band_name] = da.rio.reproject(
                        ref_crs,
                        shape=ref_shape,
                        transform=ref_transform,
                        resampling="bilinear",
                        nodata=np.nan,
                    )
                else:
                    aligned[band_name] = da  # Best effort
        elif native_res > target_resolution:
            # Upsample (e.g., 20m -> 10m)
            aligned[band_name] = resample_20m_to_10m(
                da, target_shape=ref_shape, target_transform=ref_transform, method="bilinear"
            )
        else:
            # Downsample (e.g., 10m -> 20m) - less common
            if hasattr(da, 'rio') and ref_transform is not None:
                target_shape_down = (ref_shape[0] // (native_res // target_resolution),
                                     ref_shape[1] // (native_res // target_resolution))
                aligned[band_name] = da.rio.reproject(
                    ref_crs,
                    shape=target_shape_down,
                    transform=ref_transform,
                    resampling="bilinear",
                    nodata=np.nan,
                )
            else:
                aligned[band_name] = da

    return aligned


def stack_bands(aligned_bands: Dict[str, xr.DataArray],
                band_order: List[str] = None) -> xr.DataArray:
    """
    Stack aligned bands into single DataArray with 'band' dimension.

    Args:
        aligned_bands: Dict of band_name -> DataArray (same shape, coords)
        band_order: Order of bands in output (default: sorted keys)

    Returns:
        DataArray with dims (band, y, x) or (time, band, y, x)
    """
    if band_order is None:
        band_order = sorted(aligned_bands.keys())

    # Verify all have same shape
    shapes = {name: da.shape[-2:] for name, da in aligned_bands.items()}
    unique_shapes = set(shapes.values())
    if len(unique_shapes) > 1:
        logger.warning(f"Bands have different shapes: {shapes}")

    # Stack
    stacked = xr.concat([aligned_bands[b] for b in band_order], dim="band")
    stacked.coords["band"] = band_order
    stacked.attrs["band_order"] = band_order

    logger.info(f"Stacked bands: {stacked.shape} (band, y, x)")
    return stacked


def tile_patches(da: xr.DataArray,
                 patch_size: int = 64,
                 stride: int = 32,
                 min_valid_fraction: float = 0.5,
                 valid_mask: xr.DataArray = None) -> List[Dict]:
    """
    Extract overlapping patches from DataArray.

    Args:
        da: Input DataArray (..., y, x) or (band, y, x) or (time, band, y, x)
        patch_size: Patch size in pixels (square)
        stride: Stride between patches (overlap = patch_size - stride)
        min_valid_fraction: Minimum fraction of valid (non-NaN) pixels
        valid_mask: Optional boolean mask (True = valid)

    Returns:
        List of dicts with 'patch' (DataArray), 'window' (y_slice, x_slice), 'index'
    """
    # Get spatial dimensions
    spatial_dims = da.dims[-2:]
    h, w = da.shape[-2:]

    patches = []
    patch_idx = 0

    for y_start in range(0, h - patch_size + 1, stride):
        for x_start in range(0, w - patch_size + 1, stride):
            y_end = y_start + patch_size
            x_end = x_start + patch_size

            # Extract patch
            patch = da.isel({spatial_dims[0]: slice(y_start, y_end),
                             spatial_dims[1]: slice(x_start, x_end)})

            # Check validity
            if valid_mask is not None:
                mask_patch = valid_mask.isel({spatial_dims[0]: slice(y_start, y_end),
                                              spatial_dims[1]: slice(x_start, x_end)})
                valid_frac = mask_patch.mean().values
            else:
                # Check for NaN in patch
                valid_frac = 1.0 - (np.isnan(patch.values).sum() / patch.size)

            if valid_frac >= min_valid_fraction:
                patches.append({
                    "patch": patch,
                    "window": (slice(y_start, y_end), slice(x_start, x_end)),
                    "index": patch_idx,
                    "valid_fraction": float(valid_frac),
                    "center_pixel": (y_start + patch_size // 2, x_start + patch_size // 2),
                })
                patch_idx += 1

    logger.info(f"Extracted {len(patches)} patches (size={patch_size}, stride={stride}, min_valid={min_valid_fraction})")
    return patches


def patches_to_array(patches: List[Dict], patch_key: str = "patch") -> np.ndarray:
    """
    Convert list of patch dicts to numpy array.

    Args:
        patches: List from tile_patches()
        patch_key: Key for patch DataArray in dict

    Returns:
        Array of shape (n_patches, *patch_shape)
    """
    patch_arrays = [p[patch_key].values for p in patches]
    return np.stack(patch_arrays, axis=0)


def reconstruct_from_patches(patches: List[Dict],
                             output_shape: Tuple[int, int],
                             patch_key: str = "patch",
                             aggregation: str = "mean") -> xr.DataArray:
    """
    Reconstruct full image from patches (handles overlap).

    Args:
        patches: List from tile_patches()
        output_shape: (height, width) of output
        patch_key: Key for patch DataArray
        aggregation: How to handle overlaps ('mean', 'max', 'first')

    Returns:
        Reconstructed DataArray
    """
    # Get template from first patch
    template = patches[0][patch_key]
    spatial_dims = template.dims[-2:]

    # Initialize accumulation arrays
    if aggregation == "mean":
        acc = np.zeros(output_shape, dtype=np.float32)
        count = np.zeros(output_shape, dtype=np.float32)
    elif aggregation == "max":
        acc = np.full(output_shape, -np.inf, dtype=np.float32)
    else:  # first
        acc = np.full(output_shape, np.nan, dtype=np.float32)
        filled = np.zeros(output_shape, dtype=bool)

    for p in patches:
        patch_data = p[patch_key].values
        y_slice, x_slice = p["window"]

        # Handle multi-band patches
        if patch_data.ndim == 3:  # (band, h, w)
            for b in range(patch_data.shape[0]):
                _accumulate_band(acc, count, filled, patch_data[b], y_slice, x_slice, aggregation)
        else:  # (h, w)
            _accumulate_band(acc, count, filled, patch_data, y_slice, x_slice, aggregation)

    if aggregation == "mean":
        result = np.divide(acc, count, out=np.full_like(acc, np.nan), where=count > 0)
    elif aggregation == "max":
        result = np.where(np.isinf(acc), np.nan, acc)
    else:
        result = np.where(filled, acc, np.nan)

    # Create output DataArray with template coords
    coords = {k: v for k, v in template.coords.items() if k not in spatial_dims}
    coords[spatial_dims[0]] = template.coords[spatial_dims[0]][:output_shape[0]]
    coords[spatial_dims[1]] = template.coords[spatial_dims[1]][:output_shape[1]]

    result_da = xr.DataArray(result, dims=spatial_dims, coords=coords, name=template.name, attrs=template.attrs)
    return result_da


def _accumulate_band(acc, count, filled, patch_data, y_slice, x_slice, aggregation):
    """Helper for patch reconstruction."""
    y_start, y_end = y_slice.start, y_slice.stop
    x_start, x_end = x_slice.start, x_slice.stop

    if aggregation == "mean":
        valid = ~np.isnan(patch_data)
        acc[y_start:y_end, x_start:x_end] += np.where(valid, patch_data, 0)
        count[y_start:y_end, x_start:x_end] += valid.astype(float)
    elif aggregation == "max":
        np.maximum(acc[y_start:y_end, x_start:x_end], patch_data, out=acc[y_start:y_end, x_start:x_end])
    else:  # first
        mask = ~filled[y_start:y_end, x_start:x_end] & ~np.isnan(patch_data)
        acc[y_start:y_end, x_start:x_end][mask] = patch_data[mask]
        filled[y_start:y_end, x_start:x_end] |= mask


if __name__ == "__main__":
    import xarray as xr
    import numpy as np

    # Test resampling
    da_20m = xr.DataArray(
        np.random.rand(100, 100).astype(np.float32),
        dims=['y', 'x'],
        name='B05'
    )
    da_20m.rio.write_crs("EPSG:4326", inplace=True)
    da_20m.rio.set_nodata(np.nan, inplace=True)

    print("Testing resample_20m_to_10m:")
    da_10m = resample_20m_to_10m(da_20m)
    print(f"  20m: {da_20m.shape} -> 10m: {da_10m.shape}")

    # Test tiling
    print("\nTesting tile_patches:")
    da_test = xr.DataArray(np.random.rand(3, 256, 256), dims=['band', 'y', 'x'])
    patches = tile_patches(da_test, patch_size=64, stride=32)
    print(f"  Extracted {len(patches)} patches")

    # Test reconstruction
    print("\nTesting reconstruct_from_patches:")
    recon = reconstruct_from_patches(patches, (256, 256))
    print(f"  Reconstructed: {recon.shape}")