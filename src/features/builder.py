"""Feature matrix builder - combines spectral, temporal, spatial features."""

import numpy as np
import pandas as pd
import xarray as xr
from loguru import logger
from typing import Dict, List, Optional, Tuple, Union, Any
from pathlib import Path
import yaml

from .spectral import extract_all_spectral_features
from .temporal import extract_temporal_features, anomaly_timing_features
from .spatial import compute_all_spatial_features


class FeatureBuilder:
    """
    Builds feature matrices from preprocessed Sentinel-2 data.

    Handles both Track A (patch-based, supervised) and Track B (time series, unsupervised).
    """

    def __init__(self, config: Dict = None):
        """
        Initialize feature builder.

        Args:
            config: Configuration dict with feature extraction parameters
        """
        self.config = config or {}
        self.feature_names = []
        self.feature_types = {}  # Track feature type for each feature

    def build_from_patches(
        self,
        patches: np.ndarray,
        band_names: List[str],
        indices_dict: Dict[str, np.ndarray] = None,
        metadata: Dict = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Build feature matrix from spectral patches (Track A).

        Args:
            patches: (n_patches, n_bands, H, W) or (n_patches, H, W, n_bands)
            band_names: Band names
            indices_dict: Pre-computed indices per patch (optional)
            metadata: Additional metadata per patch (labels, groups, dates)

        Returns:
            feature_matrix: (n_patches, n_features)
            feature_names: List of feature names
        """
        logger.info(f"Building features from {len(patches)} patches, {len(band_names)} bands")

        # Handle patch format
        if patches.ndim == 4:
            if patches.shape[1] <= 12 and patches.shape[-1] > 12:
                patches = np.transpose(patches, (0, 3, 1, 2))
            n_patches, n_bands, H, W = patches.shape
        else:
            raise ValueError("Patches must be 4D: (n_patches, n_bands, H, W)")

        all_features = {}
        all_names = []

        # 1. Spectral features (per patch statistics)
        # Reshape to (n_patches, H*W, n_bands) for spectral functions
        spectral_data = patches.reshape(n_patches, H * W, n_bands)
        spectral_features = extract_all_spectral_features(spectral_data, band_names)

        for name, values in spectral_features.items():
            # Average over pixels within patch
            if values.ndim > 1:
                values = np.nanmean(values, axis=1)
            all_features[name] = values
            all_names.append(name)
            self.feature_types[name] = 'spectral'

        # 2. Add pre-computed indices if provided
        if indices_dict:
            for idx_name, idx_values in indices_dict.items():
                if idx_values.ndim > 1:
                    # Average over spatial dims
                    idx_values = np.nanmean(idx_values.reshape(n_patches, -1), axis=1)
                all_features[f"idx_{idx_name}"] = idx_values
                all_names.append(f"idx_{idx_name}")
                self.feature_types[f"idx_{idx_name}"] = 'index'

        # 3. Spatial features (texture, morphology) - optional, slower
        if self.config.get('include_spatial', False):
            spatial_features = compute_all_spatial_features(
                patches, band_names,
                include_texture=self.config.get('include_texture', True),
                include_morphology=self.config.get('include_morphology', False),
            )
            for name, values in spatial_features.items():
                all_features[name] = values
                all_names.append(name)
                self.feature_types[name] = 'spatial'

        # 4. Metadata features
        if metadata:
            for key, values in metadata.items():
                if isinstance(values, (list, np.ndarray)) and len(values) == n_patches:
                    all_features[f"meta_{key}"] = np.array(values)
                    all_names.append(f"meta_{key}")
                    self.feature_types[f"meta_{key}"] = 'metadata'

        # Build matrix
        feature_matrix = np.column_stack([all_features[name] for name in all_names])

        # Handle NaN
        nan_mask = np.isnan(feature_matrix).any(axis=1)
        if nan_mask.any():
            logger.warning(f"{nan_mask.sum()} patches have NaN features, filling with column medians")
            col_medians = np.nanmedian(feature_matrix, axis=0)
            for i in range(feature_matrix.shape[1]):
                nan_cols = np.isnan(feature_matrix[:, i])
                feature_matrix[nan_cols, i] = col_medians[i]

        self.feature_names = all_names
        logger.info(f"Built feature matrix: {feature_matrix.shape} ({len(all_names)} features)")

        return feature_matrix, all_names

    def build_from_timeseries(
        self,
        ds: xr.Dataset,
        feature_vars: List[str] = None,
        anomaly_scores: np.ndarray = None,
    ) -> pd.DataFrame:
        """
        Build feature matrix from time series Dataset (Track B).

        Args:
            ds: xarray Dataset with (time, y, x) dimensions
            feature_vars: Variables to use as features (default: all except masks)
            anomaly_scores: Pre-computed anomaly scores (n_time, n_y, n_x)

        Returns:
            DataFrame with features per valid pixel-time
        """
        logger.info(f"Building features from time series: {ds.dims}")

        if feature_vars is None:
            feature_vars = [v for v in ds.data_vars if v not in ['valid_mask', 'water_mask', 'cloud_mask', 'SCL', 'visual']]

        # Get valid mask
        if 'valid_mask' in ds:
            valid = ds['valid_mask'].values  # (time, y, x)
        else:
            valid = np.ones_like(ds[feature_vars[0]].values, dtype=bool)

        n_time, n_y, n_x = valid.shape
        timestamps = pd.DatetimeIndex(ds.time.values)

        # Collect features per valid pixel-time
        feature_list = []

        # For memory efficiency, process in chunks
        # Here we do a simple approach - extract for each timestep
        for t in range(n_time):
            valid_t = valid[t]
            if not valid_t.any():
                continue

            valid_idx = np.where(valid_t)
            n_valid = len(valid_idx[0])

            row_data = {
                'time_idx': t,
                'datetime': timestamps[t],
                'y_idx': valid_idx[0],
                'x_idx': valid_idx[1],
            }

            # Feature variables
            for var in feature_vars:
                if var in ds:
                    row_data[var] = ds[var].values[t, valid_idx[0], valid_idx[1]]

            # Temporal features (need full time series per pixel)
            # We'll compute these in a second pass

            df_t = pd.DataFrame(row_data)
            feature_list.append(df_t)

        if not feature_list:
            logger.warning("No valid pixels found!")
            return pd.DataFrame()

        features_df = pd.concat(feature_list, ignore_index=True)
        logger.info(f"Initial features: {features_df.shape}")

        # Add temporal features per pixel location
        # Group by pixel location
        features_df = self._add_temporal_features(features_df, ds, feature_vars, timestamps)

        # Add anomaly timing features if provided
        if anomaly_scores is not None:
            features_df = self._add_anomaly_timing(features_df, anomaly_scores, timestamps)

        return features_df

    def _add_temporal_features(
        self,
        features_df: pd.DataFrame,
        ds: xr.Dataset,
        feature_vars: List[str],
        timestamps: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Add temporal features computed per pixel location."""
        logger.info("Adding temporal features...")

        # Get unique pixel locations
        pixel_groups = features_df.groupby(['y_idx', 'x_idx'])
        temporal_features = []

        for (y, x), group in pixel_groups:
            # Get full time series for this pixel for each feature var
            pixel_features = {}

            for var in feature_vars:
                if var not in ds:
                    continue
                ts = ds[var].values[:, y, x]  # (n_time,)
                if np.all(np.isnan(ts)):
                    continue

                # Extract temporal features
                temp_feats = extract_temporal_features(ts, timestamps)
                # Prefix with variable name
                for k, v in temp_feats.items():
                    pixel_features[f"{var}_{k}"] = v

            if pixel_features:
                pixel_features['y_idx'] = y
                pixel_features['x_idx'] = x
                temporal_features.append(pixel_features)

        if not temporal_features:
            return features_df

        temp_df = pd.DataFrame(temporal_features)
        logger.info(f"Temporal features: {temp_df.shape}")

        # Merge with main features
        features_df = features_df.merge(temp_df, on=['y_idx', 'x_idx'], how='left')
        return features_df

    def _add_anomaly_timing(
        self,
        features_df: pd.DataFrame,
        anomaly_scores: np.ndarray,
        timestamps: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """Add anomaly timing features per pixel."""
        logger.info("Adding anomaly timing features...")

        pixel_groups = features_df.groupby(['y_idx', 'x_idx'])
        anomaly_features = []

        for (y, x), group in pixel_groups:
            ts = anomaly_scores[:, y, x]
            if np.all(np.isnan(ts)):
                continue

            anom_feats = anomaly_timing_features(ts, timestamps)
            anom_feats['y_idx'] = y
            anom_feats['x_idx'] = x
            # Convert dict of arrays to single row
            row = {}
            for k, v in anom_feats.items():
                if isinstance(v, np.ndarray) and v.ndim > 0:
                    # Take first/mean value
                    row[k] = v[0] if len(v) > 0 else np.nan
                else:
                    row[k] = v
            row['y_idx'] = y
            row['x_idx'] = x
            anomaly_features.append(row)

        if anomaly_features:
            anom_df = pd.DataFrame(anomaly_features)
            features_df = features_df.merge(anom_df, on=['y_idx', 'x_idx'], how='left')

        return features_df

    def select_features(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        feature_names: List[str] = None,
        method: str = 'variance',
        threshold: float = 0.01,
        max_features: int = None,
    ) -> Tuple[np.ndarray, List[str], np.ndarray]:
        """
        Feature selection.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (optional, for supervised selection)
            feature_names: Feature names
            method: 'variance', 'correlation', 'mutual_info', 'rf_importance'
            threshold: Threshold for variance/correlation
            max_features: Maximum features to keep

        Returns:
            X_selected, selected_names, selected_indices
        """
        if feature_names is None:
            feature_names = [f"f{i}" for i in range(X.shape[1])]

        if method == 'variance':
            from sklearn.feature_selection import VarianceThreshold
            selector = VarianceThreshold(threshold=threshold)
            X_sel = selector.fit_transform(X)
            selected_idx = selector.get_support(indices=True)

        elif method == 'correlation':
            # Remove highly correlated features
            corr_matrix = np.corrcoef(X, rowvar=False)
            np.fill_diagonal(corr_matrix, 0)
            high_corr = np.abs(corr_matrix) > (1 - threshold)
            to_remove = set()
            for i in range(len(high_corr)):
                for j in range(i+1, len(high_corr)):
                    if high_corr[i, j] and i not in to_remove:
                        to_remove.add(j)
            selected_idx = np.array([i for i in range(X.shape[1]) if i not in to_remove])
            X_sel = X[:, selected_idx]

        elif method == 'mutual_info' and y is not None:
            from sklearn.feature_selection import mutual_info_classif
            mi = mutual_info_classif(X, y, random_state=42)
            selected_idx = np.argsort(mi)[::-1]
            if max_features:
                selected_idx = selected_idx[:max_features]
            X_sel = X[:, selected_idx]

        elif method == 'rf_importance' and y is not None:
            from sklearn.ensemble import RandomForestClassifier
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X, y)
            importances = rf.feature_importances_
            selected_idx = np.argsort(importances)[::-1]
            if max_features:
                selected_idx = selected_idx[:max_features]
            X_sel = X[:, selected_idx]

        else:
            # No selection
            selected_idx = np.arange(X.shape[1])
            X_sel = X

        selected_names = [feature_names[i] for i in selected_idx]
        logger.info(f"Feature selection ({method}): {X.shape[1]} -> {X_sel.shape[1]} features")

        return X_sel, selected_names, selected_idx

    def save_feature_matrix(
        self,
        X: np.ndarray,
        feature_names: List[str],
        y: np.ndarray = None,
        groups: np.ndarray = None,
        output_path: str = "data/processed/features.parquet",
        metadata: Dict = None,
    ):
        """Save feature matrix with metadata."""
        df = pd.DataFrame(X, columns=feature_names)
        if y is not None:
            df['label'] = y
        if groups is not None:
            df['group'] = groups
        if metadata:
            for k, v in metadata.items():
                df.attrs[k] = v

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved feature matrix to {output_path}")

    def load_feature_matrix(self, input_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """Load feature matrix from parquet."""
        df = pd.read_parquet(input_path)
        feature_names = [c for c in df.columns if c not in ['label', 'group']]
        X = df[feature_names].values
        y = df['label'].values if 'label' in df.columns else None
        groups = df['group'].values if 'group' in df.columns else None
        return X, y, groups, feature_names


def build_feature_matrix(
    data: Union[np.ndarray, xr.Dataset, pd.DataFrame],
    mode: str = 'patches',
    **kwargs,
) -> Tuple[np.ndarray, List[str]]:
    """
    Convenience function to build feature matrix.

    Args:
        data: Input data (patches array, xarray Dataset, or DataFrame)
        mode: 'patches' (Track A) or 'timeseries' (Track B)
        **kwargs: Arguments for FeatureBuilder methods

    Returns:
        feature_matrix, feature_names
    """
    builder = FeatureBuilder(kwargs.get('config'))

    if mode == 'patches':
        return builder.build_from_patches(
            data,
            kwargs['band_names'],
            kwargs.get('indices_dict'),
            kwargs.get('metadata'),
        )
    elif mode == 'timeseries':
        df = builder.build_from_timeseries(
            data,
            kwargs.get('feature_vars'),
            kwargs.get('anomaly_scores'),
        )
        # Convert to array
        feature_cols = [c for c in df.columns if c not in ['time_idx', 'datetime', 'y_idx', 'x_idx']]
        return df[feature_cols].values, feature_cols
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    # Test
    np.random.seed(42)
    n_patches = 100
    n_bands = 10
    H, W = 16, 16
    band_names = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]

    patches = np.random.rand(n_patches, n_bands, H, W).astype(np.float32)

    builder = FeatureBuilder({'include_spatial': True, 'include_texture': True})
    X, names = builder.build_from_patches(patches, band_names)
    print(f"Feature matrix: {X.shape}")
    print(f"Feature types: {set(builder.feature_types.values())}")
    print(f"Sample features: {names[:10]}")