#!/usr/bin/env python
"""
Preprocess Amfitrite dataset for Track A (Supervised Classification).

Usage:
    python scripts/preprocess_track_a.py --input data/raw/amfitrite/amfitrite_sample.parquet --output data/processed/track_a/
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preprocessing import PreprocessingPipeline, PipelineConfig
from preprocessing.indices import compute_all_indices, DEFAULT_INDICES


def setup_logging():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")


def load_config(config_path: str = "configs/track_a.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def extract_bands_from_amfitrite(df: pd.DataFrame, band_columns: list) -> dict:
    """
    Extract band arrays from Amfitrite DataFrame.

    Amfitrite stores patches as rows with bands as columns.
    We need to reshape to (n_patches, height, width) or similar.
    """
    logger.info(f"Extracting bands from Amfitrite DataFrame (shape={df.shape})")

    # Check if bands are stored as arrays or scalars
    sample_row = df.iloc[0]
    band_data = {}

    for band in band_columns:
        if band in df.columns:
            vals = df[band].values
            # Check if it's a scalar per patch or an array
            if hasattr(vals[0], '__len__') and not isinstance(vals[0], str):
                # Array per patch - stack
                band_data[band] = np.stack(vals)
                logger.info(f"  {band}: array per patch, shape={band_data[band].shape}")
            else:
                # Scalar per patch - this is patch-level statistics
                band_data[band] = vals
                logger.info(f"  {band}: scalar per patch, shape={band_data[band].shape}")
        else:
            logger.warning(f"Band {band} not found in DataFrame")

    return band_data


def create_patch_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Create feature matrix from Amfitrite patches.

    Each row = one patch, columns = spectral bands + indices + metadata.
    """
    logger.info("Creating feature matrix from patches...")

    hf_config = config["amfitrite"]
    band_names = hf_config["bands"]
    mask_bands = hf_config.get("mask_bands", [])

    # Identify band columns in DataFrame
    band_cols = [c for c in df.columns if any(b in c for b in band_names)]
    logger.info(f"Found band columns: {band_cols}")

    # For now, assume each patch has pre-computed statistics per band
    # We'll compute indices from band means if available

    feature_rows = []

    for idx, row in df.iterrows():
        # Extract band values for this patch
        patch_bands = {}
        for band in band_names:
            # Try various column name formats
            col_candidates = [band, band.lower(), f"{band}_mean", f"mean_{band}"]
            for col in col_candidates:
                if col in row.index:
                    patch_bands[band] = row[col]
                    break

        if not patch_bands:
            logger.warning(f"Patch {idx}: no band data found")
            continue

        # Convert to DataArrays for index computation
        import xarray as xr
        band_da = {}
        for b, v in patch_bands.items():
            if isinstance(v, (list, np.ndarray)):
                # Array - compute mean
                band_da[b] = xr.DataArray(np.array(v).mean(), name=b)
            else:
                band_da[b] = xr.DataArray(float(v), name=b)

        # Compute indices
        try:
            indices = compute_all_indices(band_da, indices_list=DEFAULT_INDICES)
            index_values = {k: float(v.values) for k, v in indices.items()}
        except Exception as e:
            logger.warning(f"Patch {idx}: index computation failed: {e}")
            index_values = {}

        # Combine features
        feature_row = {**{f"band_{k}": v for k, v in patch_bands.items()}, **index_values}

        # Add metadata
        for meta_col in ['lake_id', 'h3_cell_id', 'acquisition_date', 'label']:
            if meta_col in row.index:
                feature_row[meta_col] = row[meta_col]

        feature_rows.append(feature_row)

        if idx % 100 == 0:
            logger.debug(f"Processed {idx+1}/{len(df)} patches")

    features_df = pd.DataFrame(feature_rows)
    logger.info(f"Created feature matrix: {features_df.shape}")

    return features_df


def main():
    parser = argparse.ArgumentParser(description="Preprocess Amfitrite for Track A")
    parser.add_argument("--config", default="configs/track_a.yaml", help="Config file")
    parser.add_argument("--input", default="data/raw/amfitrite/amfitrite_sample.parquet", help="Input parquet")
    parser.add_argument("--output-dir", default="data/processed/track_a", help="Output directory")
    parser.add_argument("--output-name", default="features.parquet", help="Output filename")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / args.output_name

    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        logger.error("Run: python scripts/download_amfitrite.py first")
        sys.exit(1)

    logger.info(f"Loading Amfitrite data from {input_path}")
    df = pd.read_parquet(input_path)
    logger.info(f"Loaded {len(df)} patches, {len(df.columns)} columns")

    # Check structure
    logger.info(f"Columns: {list(df.columns)}")
    if 'label' in df.columns:
        logger.info(f"Label distribution:\n{df['label'].value_counts()}")

    # Create features
    features_df = create_patch_features(df, config)

    # Save
    features_df.to_parquet(output_path, index=False)
    logger.success(f"Saved features to {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)"

    # Also save train/val/test splits based on spatial/temporal groups
    cv_config = config.get("cv", {})
    if cv_config.get("strategy") == "spatial_temporal":
        from sklearn.model_selection import GroupShuffleSplit

        # Spatial split
        group_col = cv_config.get("spatial_groups", "lake_id")
        if group_col in features_df.columns:
            groups = features_df[group_col]
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            train_idx, test_idx = next(gss.split(features_df, groups=groups))

            train_df = features_df.iloc[train_idx]
            test_df = features_df.iloc[test_idx]

            # Temporal split within train
            date_col = cv_config.get("temporal_column", "acquisition_date")
            if date_col in train_df.columns:
                train_df[date_col] = pd.to_datetime(train_df[date_col])
                train_years = cv_config.get("train_years", [2019, 2020])
                val_years = cv_config.get("val_years", [2021])

                val_mask = train_df[date_col].dt.year.isin(val_years)
                val_df = train_df[val_mask]
                train_df = train_df[~val_mask]

                logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

                train_df.to_parquet(output_dir / "train.parquet", index=False)
                val_df.to_parquet(output_dir / "val.parquet", index=False)
                test_df.to_parquet(output_dir / "test.parquet", index=False)

                logger.success("Saved train/val/test splits")


if __name__ == "__main__":
    main()