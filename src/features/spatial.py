"""Spatial feature extraction for Sentinel-2 patches (texture, morphology)."""

import numpy as np
import xarray as xr
from loguru import logger
from typing import Dict, List, Optional, Tuple
from scipy import ndimage, stats
from skimage.feature import graycomatrix, graycoprops
from skimage.morphology import disk, opening, closing
from skimage.measure import label, regionprops


def compute_texture_features(
    patch: np.ndarray,
    distances: List[int] = [1, 2],
    angles: List[float] = [0, np.pi/4, np.pi/2, 3*np.pi/4],
    properties: List[str] = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM'],
) -> Dict[str, float]:
    """
    Compute GLCM texture features for a 2D patch.

    Args:
        patch: 2D array (H, W) - single band
        distances: Pixel pair distances
        angles: Angles in radians
        properties: GLCM properties to compute

    Returns:
        Dict of texture features
    """
    # Normalize to 0-255 for GLCM
    patch_norm = patch.copy()
    valid = ~np.isnan(patch_norm)
    if not valid.any():
        return {f"glcm_{p}": np.nan for p in properties}

    pmin, pmax = np.nanpercentile(patch_norm[valid], [2, 98])
    patch_norm = np.clip(patch_norm, pmin, pmax)
    patch_norm = ((patch_norm - pmin) / (pmax - pmin + 1e-10) * 255).astype(np.uint8)
    patch_norm[~valid] = 0

    features = {}
    try:
        glcm = graycomatrix(patch_norm, distances=distances, angles=angles,
                            levels=256, symmetric=True, normed=True)

        for prop in properties:
            vals = graycoprops(glcm, prop)
            # Average over distances and angles
            features[f"glcm_{prop}"] = float(np.mean(vals))
    except Exception as e:
        logger.warning(f"GLCM failed: {e}")
        for prop in properties:
            features[f"glcm_{prop}"] = np.nan

    return features


def compute_morphological_features(
    binary_mask: np.ndarray,
    min_area: int = 10,
) -> Dict[str, float]:
    """
    Compute morphological features from binary mask.

    Args:
        binary_mask: 2D boolean array
        min_area: Minimum region area

    Returns:
        Dict of morphological features
    """
    features = {}

    if not binary_mask.any():
        return {
            'n_regions': 0,
            'total_area': 0,
            'mean_area': 0,
            'max_area': 0,
            'mean_eccentricity': 0,
            'mean_solidity': 0,
            'mean_extent': 0,
        }

    # Label connected components
    labeled = label(binary_mask, connectivity=2)
    regions = regionprops(labeled)

    # Filter by area
    regions = [r for r in regions if r.area >= min_area]

    features['n_regions'] = len(regions)
    features['total_area'] = sum(r.area for r in regions)

    if regions:
        areas = [r.area for r in regions]
        features['mean_area'] = np.mean(areas)
        features['max_area'] = np.max(areas)
        features['std_area'] = np.std(areas)

        features['mean_eccentricity'] = np.mean([r.eccentricity for r in regions])
        features['mean_solidity'] = np.mean([r.solidity for r in regions])
        features['mean_extent'] = np.mean([r.extent for r in regions])

        # Orientation (for elongated features)
        orientations = [r.orientation for r in regions if r.orientation != 0]
        if orientations:
            features['mean_orientation'] = np.mean(orientations)
        else:
            features['mean_orientation'] = 0

        # Bounding box features
        bboxes = [r.bbox for r in regions]
        heights = [b[2] - b[0] for b in bboxes]
        widths = [b[3] - b[1] for b in bboxes]
        features['mean_height'] = np.mean(heights)
        features['mean_width'] = np.mean(widths)
        features['mean_aspect_ratio'] = np.mean([h/w if w > 0 else 0 for h, w in zip(heights, widths)])
    else:
        for k in ['mean_area', 'max_area', 'std_area', 'mean_eccentricity',
                  'mean_solidity', 'mean_extent', 'mean_orientation',
                  'mean_height', 'mean_width', 'mean_aspect_ratio']:
            features[k] = 0

    return features


def compute_fractal_dimension(
    patch: np.ndarray,
    threshold: float = None,
) -> float:
    """
    Estimate fractal dimension using box-counting method.

    Args:
        patch: 2D array
        threshold: Binarization threshold (default: median)

    Returns:
        Fractal dimension estimate
    """
    valid = ~np.isnan(patch)
    if not valid.any():
        return np.nan

    if threshold is None:
        threshold = np.nanmedian(patch[valid])

    binary = (patch > threshold) & valid

    # Box counting at multiple scales
    scales = np.arange(2, min(patch.shape) // 2, 2)
    counts = []

    for scale in scales:
        # Downsample by scale
        h, w = patch.shape
        h_scaled, w_scaled = h // scale, w // scale
        if h_scaled < 2 or w_scaled < 2:
            break

        # Count boxes containing foreground
        boxes = binary[:h_scaled*scale, :w_scaled*scale].reshape(h_scaled, scale, w_scaled, scale)
        box_counts = np.sum(boxes, axis=(1, 3))
        n_boxes = np.sum(box_counts > 0)
        counts.append(n_boxes)

    if len(counts) < 3:
        return np.nan

    # Linear fit: log(N) vs log(1/scale)
    log_scales = np.log(1.0 / scales[:len(counts)])
    log_counts = np.log(counts)

    try:
        coeffs = np.polyfit(log_scales, log_counts, 1)
        return float(coeffs[0])  # fractal dimension = slope
    except:
        return np.nan


def compute_edge_features(
    patch: np.ndarray,
    sigma: float = 1.0,
) -> Dict[str, float]:
    """
    Compute edge-based features (Canny, Sobel).

    Args:
        patch: 2D array
        sigma: Gaussian sigma for Canny

    Returns:
        Dict of edge features
    """
    from skimage.feature import canny
    from skimage.filters import sobel

    valid = ~np.isnan(patch)
    if not valid.any():
        return {'edge_density': 0, 'edge_mean_strength': 0}

    # Fill NaN for edge detection
    patch_filled = patch.copy()
    patch_filled[~valid] = np.nanmedian(patch[valid])

    # Canny edges
    edges = canny(patch_filled, sigma=sigma, mask=valid)

    # Sobel gradient magnitude
    grad = sobel(patch_filled)
    grad[~valid] = 0

    return {
        'edge_density': float(np.mean(edges)),
        'edge_mean_strength': float(np.mean(grad[edges])),
        'edge_max_strength': float(np.max(grad[edges])) if edges.any() else 0,
    }


def compute_all_spatial_features(
    patches: np.ndarray,
    band_names: List[str] = None,
    include_texture: bool = True,
    include_morphology: bool = False,
    binary_threshold: str = 'median',
) -> Dict[str, np.ndarray]:
    """
    Extract spatial features for all patches and bands.

    Args:
        patches: (n_patches, n_bands, H, W) or (n_patches, H, W, n_bands)
        band_names: Band names
        include_texture: Compute GLCM texture
        include_morphology: Compute morphological features (needs binary mask)
        binary_threshold: How to binarize for morphology

    Returns:
        Dict of feature_name -> (n_patches,) array
    """
    # Handle both formats
    if patches.ndim == 4:
        if patches.shape[1] <= 12 and patches.shape[-1] > 12:
            # (n_patches, H, W, n_bands) -> (n_patches, n_bands, H, W)
            patches = np.transpose(patches, (0, 3, 1, 2))
        n_patches, n_bands, H, W = patches.shape
    else:
        raise ValueError(f"Expected 4D patches, got {patches.ndim}D")

    if band_names is None:
        band_names = [f"B{i}" for i in range(n_bands)]

    all_features = {f"{b}_": [] for b in band_names}

    for band_idx in range(n_bands):
        band_name = band_names[band_idx]
        band_patches = patches[:, band_idx, :, :]

        for p_idx in range(n_patches):
            patch = band_patches[p_idx]

            features = {}

            # Basic stats (per patch)
            valid = ~np.isnan(patch)
            if valid.any():
                features[f"{band_name}_patch_mean"] = np.nanmean(patch)
                features[f"{band_name}_patch_std"] = np.nanstd(patch)
                features[f"{band_name}_patch_skew"] = stats.skew(patch[valid])
                features[f"{band_name}_patch_kurt"] = stats.kurtosis(patch[valid])

            # Texture
            if include_texture:
                tex = compute_texture_features(patch)
                features.update({f"{band_name}_{k}": v for k, v in tex.items()})

            # Edges
            edges = compute_edge_features(patch)
            features.update({f"{band_name}_{k}": v for k, v in edges.items()})

            # Fractal dimension
            fd = compute_fractal_dimension(patch)
            features[f"{band_name}_fractal_dim"] = fd

            # Morphology (if requested)
            if include_morphology:
                if binary_threshold == 'median':
                    thresh = np.nanmedian(patch[valid]) if valid.any() else 0
                elif binary_threshold == 'mean':
                    thresh = np.nanmean(patch[valid]) if valid.any() else 0
                else:
                    thresh = float(binary_threshold)

                binary = (patch > thresh) & valid
                morph = compute_morphological_features(binary)
                features.update({f"{band_name}_{k}": v for k, v in morph.items()})

            # Store
            for k, v in features.items():
                all_features.setdefault(k, []).append(v)

    # Convert lists to arrays
    result = {k: np.array(v) for k, v in all_features.items()}
    return result


if __name__ == "__main__":
    # Test
    np.random.seed(42)
    n_patches = 20
    n_bands = 4
    H, W = 32, 32

    patches = np.random.rand(n_patches, n_bands, H, W).astype(np.float32)
    band_names = ["B03", "B04", "B05", "B08"]

    print("Testing spatial feature extraction...")
    features = compute_all_spatial_features(patches, band_names, include_texture=True)
    print(f"Total features: {len(features)}")
    for k, v in list(features.items())[:10]:
        print(f"  {k}: shape={v.shape}, mean={np.nanmean(v):.4f}")