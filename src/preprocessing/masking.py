"""Masking utilities for Sentinel-2: clouds, water, valid pixels."""

import numpy as np
import xarray as xr
from loguru import logger


# SCL (Scene Classification Layer) class definitions per ESA Sen2Cor
SCL_CLASSES = {
    0: "NO_DATA",
    1: "SATURATED_OR_DEFECTIVE",
    2: "DARK_AREA_PIXELS",
    3: "CLOUD_SHADOWS",
    4: "VEGETATION",
    5: "NOT_VEGETATED",
    6: "WATER",
    7: "UNCLASSIFIED",
    8: "CLOUD_MEDIUM_PROBABILITY",
    9: "CLOUD_HIGH_PROBABILITY",
    10: "THIN_CIRRUS",
    11: "SNOW_ICE",
}

# Default classes to mask (clouds, shadows, snow, defective, no_data)
DEFAULT_CLOUD_CLASSES = [3, 8, 9, 10, 11]  # shadows, medium/high clouds, cirrus, snow
DEFAULT_INVALID_CLASSES = [0, 1, 3, 8, 9, 10, 11]  # all problematic
DEFAULT_WATER_CLASS = 6


def cloud_mask(scl: xr.DataArray,
               cloud_classes: list = None,
               include_shadows: bool = True,
               include_cirrus: bool = True) -> xr.DataArray:
    """
    Create cloud mask from SCL.

    Args:
        scl: Scene Classification Layer DataArray
        cloud_classes: Custom cloud classes (default: [3,8,9,10,11])
        include_shadows: Include cloud shadows (class 3)
        include_cirrus: Include thin cirrus (class 10)

    Returns:
        Boolean DataArray (True = cloud/shadow, False = clear)
    """
    if cloud_classes is None:
        cloud_classes = DEFAULT_CLOUD_CLASSES.copy()
        if not include_shadows:
            cloud_classes = [c for c in cloud_classes if c != 3]
        if not include_cirrus:
            cloud_classes = [c for c in cloud_classes if c != 10]

    scl_vals = scl.values if hasattr(scl, 'values') else scl
    mask = np.isin(scl_vals, cloud_classes)

    result = xr.DataArray(
        mask,
        dims=scl.dims,
        coords=scl.coords,
        name="cloud_mask",
        attrs={"description": "True = cloud/shadow/cirrus", "classes": cloud_classes}
    )

    logger.debug(f"Cloud mask: {mask.sum()}/{mask.size} pixels masked ({100*mask.mean():.1f}%)")
    return result


def water_mask(scl: xr.DataArray = None,
               mndwi: xr.DataArray = None,
               mndwi_threshold: float = 0.0,
               use_scl_water: bool = True,
               scl_water_class: int = DEFAULT_WATER_CLASS) -> xr.DataArray:
    """
    Create water mask combining SCL and MNDWI.

    Args:
        scl: SCL DataArray (optional)
        mndwi: MNDWI DataArray (optional)
        mndwi_threshold: Threshold for MNDWI (default 0.0, water > 0)
        use_scl_water: Use SCL water class (6)
        scl_water_class: SCL class for water (default 6)

    Returns:
        Boolean DataArray (True = water, False = non-water)

    Note: At least one of scl or mndwi must be provided.
    """
    if scl is None and mndwi is None:
        raise ValueError("At least one of scl or mndwi must be provided")

    masks = []

    if scl is not None and use_scl_water:
        scl_vals = scl.values if hasattr(scl, 'values') else scl
        scl_water = (scl_vals == scl_water_class)
        masks.append(scl_water)
        logger.debug(f"SCL water mask: {scl_water.sum()}/{scl_water.size} pixels")

    if mndwi is not None:
        mndwi_vals = mndwi.values if hasattr(mndwi, 'values') else mndwi
        mndwi_water = (mndwi_vals > mndwi_threshold)
        masks.append(mndwi_water)
        logger.debug(f"MNDWI water mask: {mndwi_water.sum()}/{mndwi_water.size} pixels")

    # Combine masks (OR - water if either says water)
    combined = masks[0]
    for m in masks[1:]:
        combined = combined | m

    # Use reference coordinates from first available input
    ref = scl if scl is not None else mndwi

    result = xr.DataArray(
        combined,
        dims=ref.dims,
        coords=ref.coords,
        name="water_mask",
        attrs={
            "description": "True = water pixel",
            "mndwi_threshold": mndwi_threshold,
            "used_scl": scl is not None and use_scl_water,
            "used_mndwi": mndwi is not None,
        }
    )

    logger.debug(f"Combined water mask: {combined.sum()}/{combined.size} pixels ({100*combined.mean():.1f}%)")
    return result


def valid_pixel_mask(scl: xr.DataArray = None,
                     mndwi: xr.DataArray = None,
                     cloud_classes: list = None,
                     mndwi_threshold: float = 0.0,
                     require_water: bool = False) -> xr.DataArray:
    """
    Create combined valid pixel mask (clear sky, optionally water only).

    Args:
        scl: SCL DataArray
        mndwi: MNDWI DataArray
        cloud_classes: SCL classes to consider as cloud
        mndwi_threshold: MNDWI threshold for water
        require_water: If True, only return water pixels as valid

    Returns:
        Boolean DataArray (True = valid for analysis)
    """
    masks = []

    # Cloud-free mask
    if scl is not None:
        cloud = cloud_mask(scl, cloud_classes=cloud_classes)
        clear = ~cloud.values
        masks.append(clear)
        logger.debug(f"Clear sky: {clear.sum()}/{clear.size} pixels")

    # Water mask (if required or available)
    if require_water or mndwi is not None:
        water = water_mask(scl, mndwi, mndwi_threshold, use_scl_water=bool(scl is not None))
        masks.append(water.values)
        logger.debug(f"Water constraint applied")

    if not masks:
        raise ValueError("At least one of scl or mndwi must be provided")

    combined = masks[0]
    for m in masks[1:]:
        combined = combined & m

    ref = scl if scl is not None else mndwi

    result = xr.DataArray(
        combined,
        dims=ref.dims,
        coords=ref.coords,
        name="valid_pixel_mask",
        attrs={
            "description": "True = valid pixel for analysis",
            "cloud_free": scl is not None,
            "water_only": require_water,
        }
    )

    logger.debug(f"Valid pixel mask: {combined.sum()}/{combined.size} pixels ({100*combined.mean():.1f}%)")
    return result


def dilate_mask(mask: xr.DataArray, radius: int = 1) -> xr.DataArray:
    """
    Morphological dilation of boolean mask (to expand cloud/shadow buffer).

    Args:
        mask: Boolean DataArray
        radius: Dilation radius in pixels

    Returns:
        Dilated boolean DataArray
    """
    from scipy.ndimage import binary_dilation

    if radius <= 0:
        return mask

    dilated = binary_dilation(mask.values, structure=np.ones((2*radius+1, 2*radius+1)))

    return xr.DataArray(
        dilated,
        dims=mask.dims,
        coords=mask.coords,
        name=mask.name + "_dilated",
        attrs={**mask.attrs, "dilated_radius": radius}
    )


def erode_mask(mask: xr.DataArray, radius: int = 1) -> xr.DataArray:
    """Morphological erosion of boolean mask."""
    from scipy.ndimage import binary_erosion

    if radius <= 0:
        return mask

    eroded = binary_erosion(mask.values, structure=np.ones((2*radius+1, 2*radius+1)))

    return xr.DataArray(
        eroded,
        dims=mask.dims,
        coords=mask.coords,
        name=mask.name + "_eroded",
        attrs={**mask.attrs, "eroded_radius": radius}
    )


def mask_to_polygons(mask: xr.DataArray, min_area: int = 10) -> list:
    """
    Convert boolean mask to list of polygons (shapely).

    Args:
        mask: Boolean DataArray
        min_area: Minimum area in pixels

    Returns:
        List of shapely Polygons
    """
    try:
        from shapely.geometry import Polygon, MultiPolygon
        from skimage.measure import find_contours
    except ImportError:
        logger.warning("shapely/skimage not available for polygonization")
        return []

    # Find contours at 0.5 level (boolean boundary)
    contours = find_contours(mask.values.astype(float), 0.5)

    polygons = []
    for contour in contours:
        if len(contour) >= 3:
            # Convert pixel coordinates to geographic if transform available
            poly = Polygon(contour[:, ::-1])  # (row, col) -> (x, y)
            if poly.area >= min_area:
                polygons.append(poly)

    return polygons


if __name__ == "__main__":
    import xarray as xr
    import numpy as np

    # Test
    scl_data = np.random.choice([0, 4, 6, 8, 9], (100, 100), p=[0.05, 0.4, 0.3, 0.15, 0.1])
    scl = xr.DataArray(scl_data, dims=['y', 'x'], name='SCL')

    mndwi_data = np.random.randn(100, 100) * 0.2 + 0.1
    mndwi = xr.DataArray(mndwi_data, dims=['y', 'x'], name='MNDWI')

    print("Testing cloud_mask:")
    cm = cloud_mask(scl)
    print(f"  Cloud pixels: {cm.sum().values}")

    print("\nTesting water_mask:")
    wm = water_mask(scl, mndwi)
    print(f"  Water pixels: {wm.sum().values}")

    print("\nTesting valid_pixel_mask:")
    vm = valid_pixel_mask(scl, mndwi, require_water=True)
    print(f"  Valid water pixels: {vm.sum().values}")