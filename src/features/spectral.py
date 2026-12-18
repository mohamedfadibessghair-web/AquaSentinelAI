"""Spectral feature extraction for Sentinel-2 patches/pixels."""

import numpy as np
import xarray as xr
from loguru import logger
from typing import Dict, List, Optional, Tuple, Union
from scipy import stats
from scipy.signal import savgol_filter


def extract_spectral_stats(
    spectra: np.ndarray,
    band_names: List[str] = None,
    percentiles: List[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Extract statistical features from spectral curves.

    Args:
        spectra: Array of shape (n_samples, n_bands) or (n_samples, height, width, n_bands)
        band_names: Names of bands (for feature naming)
        percentiles: Percentiles to compute (default: [10, 25, 50, 75, 90])

    Returns:
        Dict of feature_name -> array (n_samples,) or (n_samples, height, width)
    """
    if percentiles is None:
        percentiles = [10, 25, 50, 75, 90]

    # Handle both 2D (samples x bands) and 4D (samples x H x W x bands)
    orig_shape = spectra.shape
    if spectra.ndim == 4:
        n_samples, h, w, n_bands = spectra.shape
        spectra_flat = spectra.reshape(n_samples, -1, n_bands)  # (n_samples, n_pixels, n_bands)
        spatial = True
    elif spectra.ndim == 2:
        n_samples, n_bands = spectra.shape
        spectra_flat = spectra[:, np.newaxis, :]  # (n_samples, 1, n_bands)
        spatial = False
    else:
        raise ValueError(f"Expected 2D or 4D array, got {spectra.ndim}D")

    if band_names is None:
        band_names = [f"B{i}" for i in range(n_bands)]

    features = {}

    # Basic statistics per band
    for i, band in enumerate(band_names):
        band_data = spectra_flat[:, :, i]  # (n_samples, n_pixels)

        features[f"{band}_mean"] = np.nanmean(band_data, axis=1)
        features[f"{band}_std"] = np.nanstd(band_data, axis=1)
        features[f"{band}_min"] = np.nanmin(band_data, axis=1)
        features[f"{band}_max"] = np.nanmax(band_data, axis=1)
        features[f"{band}_median"] = np.nanmedian(band_data, axis=1)

        for p in percentiles:
            features[f"{band}_p{int(p)}"] = np.nanpercentile(band_data, p, axis=1)

        # Skewness and kurtosis
        features[f"{band}_skew"] = stats.skew(band_data, axis=1, nan_policy='omit')
        features[f"{band}_kurt"] = stats.kurtosis(band_data, axis=1, nan_policy='omit')

    # Cross-band statistics
    features["spectral_mean"] = np.nanmean(spectra_flat, axis=(1, 2))
    features["spectral_std"] = np.nanstd(spectra_flat, axis=(1, 2))
    features["spectral_range"] = np.nanmax(spectra_flat, axis=(1, 2)) - np.nanmin(spectra_flat, axis=(1, 2))

    # Reshape back if spatial
    if not spatial:
        features = {k: v.squeeze() for k, v in features.items()}

    return features


def compute_band_ratios(
    spectra: np.ndarray,
    band_names: List[str],
    ratio_pairs: List[Tuple[str, str]] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute band ratios for all samples.

    Args:
        spectra: (n_samples, n_bands) or (n_samples, n_pixels, n_bands)
        band_names: Band names corresponding to last axis
        ratio_pairs: List of (numerator, denominator) band name pairs

    Returns:
        Dict of ratio_name -> array
    """
    # Handle spatial
    if spectra.ndim == 3:
        n_samples, n_pixels, n_bands = spectra.shape
        spatial = True
    elif spectra.ndim == 2:
        n_samples, n_bands = spectra.shape
        spectra = spectra[:, np.newaxis, :]
        n_pixels = 1
        spatial = False
    else:
        raise ValueError(f"Expected 2D or 3D, got {spectra.ndim}D")

    band_idx = {name: i for i, name in enumerate(band_names)}

    if ratio_pairs is None:
        # Default water quality relevant ratios
        ratio_pairs = [
            ("B05", "B04"),  # Red edge / Red - chlorophyll proxy
            ("B06", "B05"),  # Red edge 2 / Red edge 1
            ("B07", "B06"),  # Red edge 3 / Red edge 2
            ("B08", "B04"),  # NIR / Red - vegetation
            ("B11", "B08"),  # SWIR1 / NIR - water content
            ("B03", "B04"),  # Green / Red - turbidity vs chlorophyll
            ("B02", "B04"),  # Blue / Red - CDOM proxy
        ]

    features = {}
    for num, den in ratio_pairs:
        if num in band_idx and den in band_idx:
            num_data = spectra[:, :, band_idx[num]]
            den_data = spectra[:, :, band_idx[den]]
            ratio_name = f"Ratio_{num}_{den}"

            # Safe division
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(np.abs(den_data) > 1e-10, num_data / den_data, np.nan)

            if not spatial:
                ratio = ratio.squeeze()
            features[ratio_name] = ratio

    return features


def compute_spectral_derivatives(
    spectra: np.ndarray,
    wavelengths: np.ndarray,
    band_names: List[str] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute spectral derivatives (first and second order).

    Args:
        spectra: (n_samples, n_bands) or (n_samples, n_pixels, n_bands)
        wavelengths: Central wavelengths for each band (nm)
        band_names: Band names

    Returns:
        Dict with derivative features
    """
    if spectra.ndim == 2:
        spectra = spectra[:, np.newaxis, :]
        spatial = False
    elif spectra.ndim == 3:
        spatial = True
    else:
        raise ValueError(f"Expected 2D or 3D, got {spectra.ndim}D")

    n_samples, n_pixels, n_bands = spectra.shape

    if band_names is None:
        band_names = [f"B{i}" for i in range(n_bands)]

    if len(wavelengths) != n_bands:
        raise ValueError(f"Wavelengths length ({len(wavelengths)}) != n_bands ({n_bands})")

    # Sort by wavelength
    sort_idx = np.argsort(wavelengths)
    wl_sorted = wavelengths[sort_idx]
    spectra_sorted = spectra[:, :, sort_idx]
    bands_sorted = [band_names[i] for i in sort_idx]

    # First derivative (finite differences)
    dwl = np.diff(wl_sorted)
    dspec = np.diff(spectra_sorted, axis=2)
    first_deriv = dspec / dwl  # (n_samples, n_pixels, n_bands-1)

    # Second derivative
    dwl2 = np.diff(wl_sorted[:-1])  # spacing between derivative points
    d2spec = np.diff(first_deriv, axis=2)
    second_deriv = d2spec / dwl2  # (n_samples, n_pixels, n_bands-2)

    features = {}

    # First derivative features
    for i, band in enumerate(bands_sorted[:-1]):
        deriv = first_deriv[:, :, i]
        features[f"d1_{band}"] = np.nanmean(deriv, axis=1) if spatial else deriv.squeeze()
        features[f"d1_{band}_abs"] = np.nanmean(np.abs(deriv), axis=1) if spatial else np.abs(deriv).squeeze()

    # Second derivative features (red edge inflection points)
    for i, band in enumerate(bands_sorted[:-2]):
        deriv2 = second_deriv[:, :, i]
        features[f"d2_{band}"] = np.nanmean(deriv2, axis=1) if spatial else deriv2.squeeze()

    # Red edge position (max first derivative in 700-750nm)
    red_edge_mask = (wl_sorted[:-1] >= 700) & (wl_sorted[:-1] <= 750)
    if red_edge_mask.any():
        re_derivs = first_deriv[:, :, red_edge_mask]
        re_wls = wl_sorted[:-1][red_edge_mask]
        max_idx = np.nanargmax(re_derivs, axis=2)
        # Get wavelength at max derivative
        rep = np.take_along_axis(re_wls, max_idx, axis=1)
        features["red_edge_position"] = np.nanmean(rep, axis=1) if spatial else rep.squeeze()
        features["red_edge_slope_max"] = np.nanmax(re_derivs, axis=2)
        features["red_edge_slope_max"] = np.nanmean(features["red_edge_slope_max"], axis=1) if spatial else features["red_edge_slope_max"].squeeze()

    return features


def spectral_curve_features(
    spectra: np.ndarray,
    wavelengths: np.ndarray,
    band_names: List[str] = None,
) -> Dict[str, np.ndarray]:
    """
    Extract shape features from spectral curves.

    Args:
        spectra: (n_samples, n_bands) or (n_samples, n_pixels, n_bands)
        wavelengths: Central wavelengths (nm)
        band_names: Band names

    Returns:
        Dict of spectral shape features
    """
    if spectra.ndim == 2:
        spectra = spectra[:, np.newaxis, :]
        spatial = False
    elif spectra.ndim == 3:
        spatial = True
    else:
        raise ValueError(f"Expected 2D or 3D, got {spectra.ndim}D")

    n_samples, n_pixels, n_bands = spectra.shape

    if band_names is None:
        band_names = [f"B{i}" for i in range(n_bands)]

    features = {}

    # Area under curve (trapezoidal integration)
    auc = np.trapz(spectra, x=wavelengths, axis=2)
    features["spectral_auc"] = np.nanmean(auc, axis=1) if spatial else auc.squeeze()

    # Normalized AUC
    wl_range = wavelengths[-1] - wavelengths[0]
    features["spectral_auc_norm"] = features["spectral_auc"] / wl_range

    # Spectral slope (linear fit)
    slope, intercept, r_value, p_value, std_err = stats.linregress(wavelengths, spectra.mean(axis=1).T)
    features["spectral_slope"] = slope if not spatial else np.array([stats.linregress(wavelengths, spectra[i].mean(axis=0))[0] for i in range(n_samples)])

    # Convexity/concavity in red edge region
    red_edge_idx = np.where((wavelengths >= 700) & (wavelengths <= 780))[0]
    if len(red_edge_idx) >= 3:
        re_spectra = spectra[:, :, red_edge_idx]
        re_wls = wavelengths[red_edge_idx]

        # Fit quadratic
        quad_coeffs = []
        for i in range(n_samples):
            coeffs = []
            for p in range(n_pixels):
                try:
                    c = np.polyfit(re_wls, re_spectra[i, p], 2)
                    coeffs.append(c[0])  # quadratic coefficient (convexity)
                except:
                    coeffs.append(np.nan)
            quad_coeffs.append(coeffs)
        quad_coeffs = np.array(quad_coeffs)
        features["red_edge_convexity"] = np.nanmean(quad_coeffs, axis=1) if spatial else np.nanmean(quad_coeffs)

    # Band depth at specific absorption features
    # Chlorophyll-a ~675nm (B04), phycocyanin ~620nm (between B03/B04)
    for target_wl, name in [(665, "chl_a"), (620, "phycocyanin"), (760, "o2_a")]:
        idx = np.argmin(np.abs(wavelengths - target_wl))
        # Continuum removal style band depth
        left_idx = max(0, idx - 1)
        right_idx = min(n_bands - 1, idx + 1)
        if left_idx != right_idx:
            continuum = np.interp(wavelengths[idx], [wavelengths[left_idx], wavelengths[right_idx]],
                                  [spectra[:, :, left_idx].mean(axis=1) if spatial else spectra[:, left_idx],
                                   spectra[:, :, right_idx].mean(axis=1) if spatial else spectra[:, right_idx]])
            band_val = spectra[:, :, idx].mean(axis=1) if spatial else spectra[:, idx]
            depth = 1 - band_val / (continuum + 1e-10)
            features[f"band_depth_{name}"] = depth if not spatial else np.nanmean(depth, axis=1)

    return features


def extract_all_spectral_features(
    spectra: np.ndarray,
    band_names: List[str],
    wavelengths: np.ndarray = None,
) -> Dict[str, np.ndarray]:
    """
    Extract all spectral features in one call.

    Args:
        spectra: (n_samples, n_bands) or (n_samples, H, W, n_bands)
        band_names: Band names
        wavelengths: Wavelengths (optional, uses S2 defaults)

    Returns:
        Combined feature dict
    """
    # Default Sentinel-2 wavelengths
    if wavelengths is None:
        S2_WL = {
            "B01": 443, "B02": 490, "B03": 560, "B04": 665,
            "B05": 705, "B06": 740, "B07": 783, "B08": 842,
            "B8A": 865, "B09": 945, "B11": 1610, "B12": 2190,
        }
        wavelengths = np.array([S2_WL.get(b, 0) for b in band_names])

    features = {}

    # 1. Basic stats
    features.update(extract_spectral_stats(spectra, band_names))

    # 2. Band ratios
    features.update(compute_band_ratios(spectra, band_names))

    # 3. Derivatives
    features.update(compute_spectral_derivatives(spectra, wavelengths, band_names))

    # 4. Curve shape
    features.update(spectral_curve_features(spectra, wavelengths, band_names))

    logger.info(f"Extracted {len(features)} spectral features")
    return features


if __name__ == "__main__":
    # Test
    np.random.seed(42)
    n_samples = 100
    band_names = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
    S2_WL = np.array([490, 560, 665, 705, 740, 783, 842, 865, 1610, 2190])

    # Simulate reflectance spectra
    spectra = np.random.rand(n_samples, len(band_names)).astype(np.float32) * 0.3
    # Add some spectral structure
    spectra[:, 2] *= 0.5  # Red lower
    spectra[:, 3:7] *= 1.5  # Red edge higher

    print("Testing spectral feature extraction...")
    features = extract_all_spectral_features(spectra, band_names, S2_WL)
    print(f"Total features: {len(features)}")
    for k, v in list(features.items())[:10]:
        print(f"  {k}: shape={v.shape}, mean={np.nanmean(v):.4f}")