#!/usr/bin/env python
"""
Preprocess Sentinel-2 time series for Ichkeul (Track B - Anomaly Detection).

Usage:
    python scripts/preprocess_track_b.py --input-dir data/raw/ichkeul --output data/processed/track_b/
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import xarray as xr
import rioxarray as rxr
import yaml
from loguru import logger
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preprocessing import PreprocessingPipeline, PipelineConfig
from preprocessing.indices import compute_all_indices, DEFAULT_INDICES


def setup_logging():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")


def load_config(config_path: str = "configs/track_b.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_ichkeul_item(item_dir: Path, assets: list) -> dict:
    """Load all bands for a single Sentinel-2 item."""
    band_data = {}
    metadata = {}

    # Load metadata
    meta_files = list(item_dir.glob("*metadata.json"))
    if meta_files:
        with open(meta_files[0]) as f:
            metadata = json.load(f)

    # Load bands
    for asset in assets:
        tif_files = list(item_dir.glob(f"*{asset}*.tif"))
        if tif_files:
            try:
                da = rxr.open_rasterio(tif_files[0], masked=True).squeeze()
                band_data[asset] = da
            except Exception as e:
                logger.warning(f"  Failed to load {asset}: {e}")

    return {"bands": band_data, "metadata": metadata, "item_id": item_dir.name}


def process_ichkeul_timeseries(config: dict, input_dir: str, output_dir: str) -> xr.Dataset:
    """Process all Ichkeul items into a time series Dataset."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pc_config = config["planetary_computer"]
    assets = pc_config["assets"]
    preprocessing_config = config["preprocessing"]

    # Find all item directories
    item_dirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    logger.info(f"Found {len(item_dirs)} Sentinel-2 items")

    if not item_dirs:
        logger.error("No items found! Run download_ichkeul.py first.")
        return None

    # Process each item
    all_items_data = []
    dates = []

    for item_dir in tqdm(item_dirs, desc="Processing items"):
        try:
            item_data = load_ichkeul_item(item_dir, assets)
            bands = item_data["bands"]

            # Check required bands
            required = ["B04", "B05", "B08", "B11", "B03", "SCL"]
            if not all(b in bands for b in required):
                logger.warning(f"Skipping {item_dir.name}: missing required bands")
                continue

            # Parse date
            dt_str = item_data["metadata"].get("datetime", item_dir.name)
            try:
                dt = pd.to_datetime(dt_str)
            except:
                dt = pd.Timestamp.now()
            dates.append(dt)

            # Run preprocessing pipeline
            pipeline_config = PipelineConfig(
                target_resolution=preprocessing_config["resampling"]["target_resolution"],
                reference_band="B04",
                indices_list=DEFAULT_INDICES,
                cloud_classes=preprocessing_config["cloud_mask"]["scl_cloud_classes"],
                mndwi_threshold=preprocessing_config["water_mask"]["mndwi_threshold"],
                use_scl_water=preprocessing_config["water_mask"]["use_scl_water"],
            )
            pipeline = PreprocessingPipeline(pipeline_config)

            # Prepare band data (convert DN to reflectance handled in pipeline)
            band_dict = {k: v for k, v in bands.items() if k != "SCL"}
            scl = bands.get("SCL")

            result = pipeline.run(band_dict, scl)

            # Store processed data
            # We'll stack bands + indices for this time step
            item_vars = {}
            for name, da in result["bands"].items():
                item_vars[name] = da
            for name, da in result["indices"].items():
                item_vars[name] = da
            item_vars["valid_mask"] = result["masks"]["valid"]

            all_items_data.append(item_vars)

        except Exception as e:
            logger.error(f"Failed to process {item_dir.name}: {e}")
            continue

    if not all_items_data:
        logger.error("No items successfully processed!")
        return None

    # Combine into time series Dataset
    logger.info("Combining into time series Dataset...")

    # Get all variable names
    all_vars = set()
    for item in all_items_data:
        all_vars.update(item.keys())

    # Build Dataset
    data_vars = {}
    for var in all_vars:
        # Stack along time dimension
        arrays = []
        for i, item in enumerate(all_items_data):
            if var in item:
                da = item[var].copy()
                da = da.expand_dims(time=1)
                da.coords["time"] = [dates[i]]
                arrays.append(da)
            else:
                # Missing variable for this time - create NaN array
                template = next(item[v] for item in all_items_data for v in item if v in all_vars)
                na_da = xr.full_like(template, np.nan).expand_dims(time=1)
                na_da.coords["time"] = [dates[i]]
                arrays.append(na_da)

        data_vars[var] = xr.concat(arrays, dim="time")

    ds = xr.Dataset(data_vars)
    ds.attrs["source"] = "Sentinel-2 L2A Planetary Computer"
    ds.attrs["location"] = "Lac Ichkeul, Tunisia"
    ds.attrs["processing_date"] = datetime.now().isoformat()
    ds.attrs["n_timesteps"] = len(dates)

    # Save as Zarr (chunked for memory efficiency)
    zarr_path = output_dir / "ichkeul_timeseries.zarr"
    logger.info(f"Saving time series to {zarr_path}")
    ds.chunk({"time": 1, "y": 512, "x": 512}).to_zarr(zarr_path, mode="w")

    # Also save features as Parquet for ML (flattened)
    save_features_parquet(ds, output_dir / "features.parquet")

    logger.success(f"Time series saved: {ds.dims}")
    return ds


def save_features_parquet(ds: xr.Dataset, output_path: Path):
    """Extract pixel-level features for anomaly detection."""
    logger.info("Extracting pixel features for anomaly detection...")

    # Select feature variables (bands + indices)
    feature_vars = [v for v in ds.data_vars if v not in ["valid_mask", "SCL", "visual"]]
    logger.info(f"Feature variables: {feature_vars}")

    # Stack spatial dimensions and filter valid pixels
    valid = ds["valid_mask"].values  # (time, y, x)

    # For memory efficiency, process in chunks
    # Here we'll just do a simple approach for moderate sizes
    n_time, n_y, n_x = valid.shape
    logger.info(f"Grid: {n_time} time x {n_y} y x {n_x} x")

    # Flatten spatial dims
    features_list = []
    coords_list = []

    for t in range(n_time):
        valid_t = valid[t]
        valid_pixels = np.where(valid_t)

        if len(valid_pixels[0]) == 0:
            continue

        n_valid = len(valid_pixels[0])
        logger.debug(f"  Time {t}: {n_valid} valid pixels")

        # Extract features for valid pixels
        feature_data = {}
        for var in feature_vars:
            feature_data[var] = ds[var].values[t, valid_pixels[0], valid_pixels[1]]

        # Coordinates
        feature_data["time_idx"] = t
        feature_data["y_idx"] = valid_pixels[0]
        feature_data["x_idx"] = valid_pixels[1]
        feature_data["datetime"] = pd.Timestamp(ds["time"].values[t])

        df = pd.DataFrame(feature_data)
        features_list.append(df)

    if features_list:
        features_df = pd.concat(features_list, ignore_index=True)
        features_df.to_parquet(output_path, index=False)
        logger.success(f"Saved features: {features_df.shape} to {output_path}")
    else:
        logger.warning("No valid pixels found!")


def main():
    parser = argparse.ArgumentParser(description="Preprocess Ichkeul Sentinel-2 time series")
    parser.add_argument("--config", default="configs/track_b.yaml", help="Config file")
    parser.add_argument("--input-dir", default="data/raw/ichkeul", help="Input directory with item folders")
    parser.add_argument("--output-dir", default="data/processed/track_b", help="Output directory")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    import pandas as pd  # Import here to avoid circular

    ds = process_ichkeul_timeseries(config, args.input_dir, args.output_dir)

    if ds is not None:
        logger.success("Track B preprocessing complete!")
        print(f"\nDataset: {ds.dims}")
        print(f"Variables: {list(ds.data_vars.keys())}")
    else:
        logger.error("Preprocessing failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()