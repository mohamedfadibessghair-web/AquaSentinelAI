"""Spectral indices computation for Sentinel-2 water quality monitoring.

All indices computed from Bottom-of-Atmosphere (BOA) reflectance (0-1 scale).
Band naming: B02=Blue, B03=Green, B04=Red, B05=RedEdge1, B06=RedEdge2, B07=RedEdge3, B08=NIR, B8A=NarrowNIR, B11=SWIR1, B12=SWIR2
"""

import numpy as np
import xarray as xr
from loguru import logger
from typing import Dict, List, Optional, Union


# Sentinel-2 band central wavelengths (nm)
S2_WAVELENGTHS = {
    "B01": 443, "B02": 490, "B03": 560, "B04": 665,
    "B05": 705, "B06": 740, "B07": 783, "B08": 842,
    "B8A": 865, "B09": 945, "B11": 1610, "B12": 2190,
}


def _safe_divide(num: Union[np.ndarray, xr.DataArray],
                 den: Union[np.ndarray, xr.DataArray],
                 fill_value: float = np.nan) -> Union[np.ndarray, xr.DataArray]:
    """Safe division with handling of zero/near-zero denominator."""
    den = np.where(np.abs(den) < 1e-10, np.nan, den)
    result = num / den
    if isinstance(result, xr.DataArray):
        result = result.where(~np.isnan(den), fill_value)
    else:
        result = np.where(np.isnan(den), fill_value, result)
    return result


def _get_band(data: Dict[str, xr.DataArray], band: str) -> xr.DataArray:
    """Get band from data dict with flexible naming."""
    # Try exact match
    if band in data:
        return data[band]
    # Try with/without leading zero
    alt = band.lstrip('B0') if band.startswith('B0') else 'B0' + band.lstrip('B')
    if alt in data:
        return data[alt]
    # Try upper/lower
    for key in data:
        if key.upper() == band.upper():
            return data[key]
    raise KeyError(f"Band {band} not found in data. Available: {list(data.keys())}")


# ============================================================
# CHLOROPHYLL-A / ALGAL BLOOM INDICES
# ============================================================

def ndci(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """
    Normalized Difference Chlorophyll Index (NDCI)
    Mishra & Mishra (2012) - for chlorophyll-a in turbid inland waters
    NDCI = (B05 - B04) / (B05 + B04)
    B05: 705nm (Red Edge 1), B04: 665nm (Red)
    Range: [-1, 1], water typically [-0.1, 0.3], blooms > 0.3
    """
    b05 = _get_band(data, "B05")
    b04 = _get_band(data, "B04")
    result = _safe_divide(b05 - b04, b05 + b04)
    result.name = "NDCI"
    result.attrs.update({
        "description": "Normalized Difference Chlorophyll Index",
        "formula": "(B05 - B04) / (B05 + B04)",
        "bands": ["B05", "B04"],
        "reference": "Mishra & Mishra (2012)",
        "typical_range": "[-0.1, 0.5]",
        "bloom_threshold": 0.3,
    })
    return result


def fai(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """
    Floating Algal Index (FAI)
    Hu et al. (2010) - detects floating algae/scums
    FAI = B08 - [B04 + (B11 - B04) * (λ_B08 - λ_B04) / (λ_B11 - λ_B04)]
    B08: 842nm (NIR), B04: 665nm (Red), B11: 1610nm (SWIR1)
    Positive values indicate surface accumulations
    """
    b08 = _get_band(data, "B08")
    b04 = _get_band(data, "B04")
    b11 = _get_band(data, "B11")

    lambda_b04 = S2_WAVELENGTHS["B04"]
    lambda_b08 = S2_WAVELENGTHS["B08"]
    lambda_b11 = S2_WAVELENGTHS["B11"]

    # Linear interpolation baseline
    baseline = b04 + (b11 - b04) * (lambda_b08 - lambda_b04) / (lambda_b11 - lambda_b04)
    result = b08 - baseline
    result.name = "FAI"
    result.attrs.update({
        "description": "Floating Algal Index",
        "formula": "B08 - [B04 + (B11-B04)*(λ8-λ4)/(λ11-λ4)]",
        "bands": ["B08", "B04", "B11"],
        "reference": "Hu et al. (2010)",
        "typical_range": "[-0.05, 0.1]",
        "positive_indicates": "surface algal accumulations",
    })
    return result


def ci_cyano(data: Dict[str, xr.DataArray], variant: str = "B5_B4") -> xr.DataArray:
    """
    Cyanobacterial Index (CI) - proxy for phycocyanin absorption
    Wynne et al. (2008) / Simis et al. (2005)
    Variants:
    - B5_B4: B05 / B04 (705/665nm) - most common
    - B6_B5: B06 / B05 (740/705nm)
    - B7_B6: B07 / B06 (783/740nm)
    Higher values suggest cyanobacteria presence (phycocyanin absorption at ~620nm affects red edge)
    """
    if variant == "B5_B4":
        num, den = "B05", "B04"
    elif variant == "B6_B5":
        num, den = "B06", "B05"
    elif variant == "B7_B6":
        num, den = "B07", "B06"
    else:
        raise ValueError(f"Unknown variant: {variant}")

    numerator = _get_band(data, num)
    denominator = _get_band(data, den)
    result = _safe_divide(numerator, denominator)
    result.name = f"CI_cyano_{variant}"
    result.attrs.update({
        "description": f"Cyanobacterial Index ({variant})",
        "formula": f"{num} / {den}",
        "bands": [num, den],
        "reference": "Wynne et al. (2008); Simis et al. (2005)",
        "note": "Proxy for phycocyanin; sensitive to background turbidity",
    })
    return result


def ndvi(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """
    Normalized Difference Vegetation Index
    NDVI = (B08 - B04) / (B08 + B04)
    B08: 842nm (NIR), B04: 665nm (Red)
    For water: typically negative to low positive; high values = emergent vegetation
    """
    b08 = _get_band(data, "B08")
    b04 = _get_band(data, "B04")
    result = _safe_divide(b08 - b04, b08 + b04)
    result.name = "NDVI"
    result.attrs.update({
        "description": "Normalized Difference Vegetation Index",
        "formula": "(B08 - B04) / (B08 + B04)",
        "bands": ["B08", "B04"],
        "reference": "Rouse et al. (1974)",
        "water_range": "[-0.2, 0.2]",
    })
    return result


def evi(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """
    Enhanced Vegetation Index (less sensitive to atmosphere/soil)
    EVI = 2.5 * (B08 - B04) / (B08 + 6*B04 - 7.5*B02 + 1)
    """
    b08 = _get_band(data, "B08")
    b04 = _get_band(data, "B04")
    b02 = _get_band(data, "B02")
    result = 2.5 * _safe_divide(b08 - b04, b08 + 6*b04 - 7.5*b02 + 1)
    result.name = "EVI"
    result.attrs.update({
        "description": "Enhanced Vegetation Index",
        "formula": "2.5 * (B08 - B04) / (B08 + 6*B04 - 7.5*B02 + 1)",
        "bands": ["B08", "B04", "B02"],
    })
    return result


# ============================================================
# WATER / WETLAND INDICES
# ============================================================

def mndwi(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """
    Modified Normalized Difference Water Index
    Xu (2006) - better for built-up areas than NDWI
    MNDWI = (B03 - B11) / (B03 + B11)
    B03: 560nm (Green), B11: 1610nm (SWIR1)
    Water > 0, built-up/land < 0
    """
    b03 = _get_band(data, "B03")
    b11 = _get_band(data, "B11")
    result = _safe_divide(b03 - b11, b03 + b11)
    result.name = "MNDWI"
    result.attrs.update({
        "description": "Modified Normalized Difference Water Index",
        "formula": "(B03 - B11) / (B03 + B11)",
        "bands": ["B03", "B11"],
        "reference": "Xu (2006)",
        "water_threshold": 0.0,
        "typical_water": "[0.1, 0.6]",
    })
    return result


def ndwi(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """
    Normalized Difference Water Index (McFeeters 1996)
    NDWI = (B03 - B08) / (B03 + B08)
    B03: Green, B08: NIR
    Water > 0, but sensitive to built-up
    """
    b03 = _get_band(data, "B03")
    b08 = _get_band(data, "B08")
    result = _safe_divide(b03 - b08, b03 + b08)
    result.name = "NDWI"
    result.attrs.update({
        "description": "Normalized Difference Water Index (McFeeters)",
        "formula": "(B03 - B08) / (B03 + B08)",
        "bands": ["B03", "B08"],
        "reference": "McFeeters (1996)",
    })
    return result


def awesh(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """
    Automated Water Extraction Shadow Enhancement Index
    Feyisa et al. (2014)
    AWEsh = 4*(MNDWI - 0.125*NDWI + 0.0625*NDVI)
    """
    mndwi_val = mndwi(data)
    ndwi_val = ndwi(data)
    ndvi_val = ndvi(data)
    result = 4 * (mndwi_val - 0.125 * ndwi_val + 0.0625 * ndvi_val)
    result.name = "AWEsh"
    result.attrs.update({
        "description": "Automated Water Extraction Shadow Enhancement Index",
        "reference": "Feyisa et al. (2014)",
    })
    return result


# ============================================================
# TURBIDITY / SUSPENDED MATTER INDICES
# ============================================================

def tsi_b04(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """Turbidity index using Red band (B04) - simple proxy for TSM."""
    b04 = _get_band(data, "B04")
    result = b04.copy()
    result.name = "TSI_B04"
    result.attrs.update({
        "description": "Turbidity proxy - Red band reflectance",
        "formula": "B04",
        "reference": "Various - red reflectance correlates with TSM",
    })
    return result


def tsi_b03_b04_ratio(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """Green/Red ratio for turbidity/chlorophyll discrimination."""
    b03 = _get_band(data, "B03")
    b04 = _get_band(data, "B04")
    result = _safe_divide(b03, b04)
    result.name = "TSI_GR_Ratio"
    result.attrs.update({
        "description": "Green/Red ratio - turbidity vs chlorophyll",
        "formula": "B03 / B04",
    })
    return result


# ============================================================
# RED EDGE INDICES
# ============================================================

def red_edge_slope(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """
    Red edge slope (linear fit slope across B05, B06, B07)
    Indicates vegetation stress / chlorophyll content
    """
    b05 = _get_band(data, "B05").values
    b06 = _get_band(data, "B06").values
    b07 = _get_band(data, "B07").values

    # Wavelengths
    wl = np.array([S2_WAVELENGTHS["B05"], S2_WAVELENGTHS["B06"], S2_WAVELENGTHS["B07"]])
    refl = np.stack([b05, b06, b07], axis=-1)  # (..., 3)

    # Linear regression slope per pixel
    # slope = cov(wl, refl) / var(wl)
    wl_mean = wl.mean()
    wl_var = ((wl - wl_mean) ** 2).sum()
    refl_mean = refl.mean(axis=-1, keepdims=True)
    cov = ((refl - refl_mean) * (wl - wl_mean)).sum(axis=-1)
    slope = cov / wl_var

    # Create output DataArray
    template = _get_band(data, "B05")
    result = xr.DataArray(slope, dims=template.dims, coords=template.coords, name="RedEdge_Slope")
    result.attrs.update({
        "description": "Red edge linear slope (B05-B07)",
        "formula": "Linear regression slope of reflectance vs wavelength",
        "bands": ["B05", "B06", "B07"],
        "units": "reflectance/nm",
    })
    return result


def red_edge_position(data: Dict[str, xr.DataArray]) -> xr.DataArray:
    """
    Red Edge Position (REP) - wavelength of maximum slope in red edge
    Approximated using linear interpolation between B05-B07
    """
    # Using Lagrangian interpolation (Guyot & Baret 1988)
    b05 = _get_band(data, "B05").values
    b06 = _get_band(data, "B06").values
    b07 = _get_band(data, "B07").values

    # REP = 700 + 40 * ( (R673+R780)/2 - R700 ) / (R740 - R700)
    # Adapted for S2 bands: B05(705), B06(740), B07(783)
    # Simplified: find max of first derivative
    rep = 705 + 35 * (b06 - b05) / (b07 - b05 + 1e-10)
    rep = np.clip(rep, 700, 780)

    template = _get_band(data, "B05")
    result = xr.DataArray(rep, dims=template.dims, coords=template.coords, name="RedEdge_Position")
    result.attrs.update({
        "description": "Red Edge Position (nm)",
        "formula": "705 + 35 * (B06 - B05) / (B07 - B05)",
        "bands": ["B05", "B06", "B07"],
        "units": "nm",
        "typical_range": "[700, 780]",
    })
    return result


# ============================================================
# GENERIC BAND RATIOS & COMBINATIONS
# ============================================================

def band_ratio(data: Dict[str, xr.DataArray], num: str, den: str) -> xr.DataArray:
    """Generic band ratio."""
    numerator = _get_band(data, num)
    denominator = _get_band(data, den)
    result = _safe_divide(numerator, denominator)
    result.name = f"Ratio_{num}_{den}"
    result.attrs.update({"formula": f"{num} / {den}", "bands": [num, den]})
    return result


def normalized_difference(data: Dict[str, xr.DataArray], band1: str, band2: str) -> xr.DataArray:
    """Generic normalized difference (band1 - band2) / (band1 + band2)."""
    b1 = _get_band(data, band1)
    b2 = _get_band(data, band2)
    result = _safe_divide(b1 - b2, b1 + b2)
    result.name = f"ND_{band1}_{band2}"
    result.attrs.update({"formula": f"({band1} - {band2}) / ({band1} + {band2})", "bands": [band1, band2]})
    return result


# ============================================================
# COMPUTE ALL INDICES
# ============================================================

SPECTRAL_INDICES = {
    # Chlorophyll / Algal blooms
    "NDCI": ndci,
    "FAI": fai,
    "CI_cyano_B5_B4": lambda d: ci_cyano(d, "B5_B4"),
    "CI_cyano_B6_B5": lambda d: ci_cyano(d, "B6_B5"),
    # Vegetation
    "NDVI": ndvi,
    "EVI": evi,
    # Water
    "MNDWI": mndwi,
    "NDWI": ndwi,
    "AWEsh": awesh,
    # Turbidity
    "TSI_B04": tsi_b04,
    "TSI_GR_Ratio": tsi_b03_b04_ratio,
    # Red edge
    "RedEdge_Slope": red_edge_slope,
    "RedEdge_Position": red_edge_position,
}

# Default subset for Track A/B (computed by default)
DEFAULT_INDICES = ["NDCI", "FAI", "CI_cyano_B5_B4", "NDVI", "MNDWI", "NDWI", "RedEdge_Slope"]


def compute_all_indices(data: Dict[str, xr.DataArray],
                        indices_list: List[str] = None,
                        include_ratios: bool = False) -> Dict[str, xr.DataArray]:
    """
    Compute multiple spectral indices from band data.

    Args:
        data: Dict of band_name -> DataArray (reflectance 0-1)
        indices_list: List of index names to compute (default: DEFAULT_INDICES)
        include_ratios: Also compute common band ratios

    Returns:
        Dict of index_name -> DataArray
    """
    if indices_list is None:
        indices_list = DEFAULT_INDICES

    results = {}
    failed = []

    for idx_name in indices_list:
        if idx_name in SPECTRAL_INDICES:
            try:
                results[idx_name] = SPECTRAL_INDICES[idx_name](data)
                logger.debug(f"Computed {idx_name}")
            except Exception as e:
                logger.warning(f"Failed to compute {idx_name}: {e}")
                failed.append(idx_name)
        else:
            logger.warning(f"Unknown index: {idx_name}")
            failed.append(idx_name)

    # Common ratios
    if include_ratios:
        ratio_pairs = [
            ("B05", "B04"), ("B06", "B05"), ("B07", "B06"),
            ("B03", "B04"), ("B08", "B04"), ("B11", "B08"),
        ]
        for num, den in ratio_pairs:
            try:
                name = f"Ratio_{num}_{den}"
                results[name] = band_ratio(data, num, den)
            except Exception as e:
                logger.warning(f"Failed ratio {num}/{den}: {e}")

    logger.info(f"Computed {len(results)} indices, {len(failed)} failed")
    if failed:
        logger.warning(f"Failed indices: {failed}")

    return results


def add_indices_to_dataset(ds: xr.Dataset,
                           indices_list: List[str] = None) -> xr.Dataset:
    """
    Compute indices and add as variables to existing Dataset.

    Args:
        ds: xarray Dataset with bands as variables
        indices_list: Indices to compute

    Returns:
        Dataset with added index variables
    """
    band_data = {var: ds[var] for var in ds.data_vars if var not in SPECTRAL_INDICES}
    indices = compute_all_indices(band_data, indices_list)

    for name, da in indices.items():
        ds[name] = da

    return ds


if __name__ == "__main__":
    import xarray as xr
    import numpy as np

    # Test with synthetic data
    shape = (100, 100)
    bands = {}
    for b in ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]:
        bands[b] = xr.DataArray(
            np.random.rand(*shape).astype(np.float32) * 0.3,
            dims=['y', 'x'],
            name=b
        )

    print("Testing index computation...")
    indices = compute_all_indices(bands)

    for name, da in indices.items():
        vals = da.values
        print(f"  {name}: mean={np.nanmean(vals):.4f}, std={np.nanstd(vals):.4f}, range=[{np.nanmin(vals):.4f}, {np.nanmax(vals):.4f}]")