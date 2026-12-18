#!/usr/bin/env python
"""
Download Amfitrite dataset sample from Hugging Face.

Usage:
    python scripts/download_amfitrite.py --sample-size 500 --output data/raw/amfitrite/amfitrite_sample.parquet
"""

import argparse
import sys
from pathlib import Path

import yaml
from datasets import load_dataset
from loguru import logger


def setup_logging():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")


def load_config(config_path: str = "configs/track_a.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def download_amfitrite_sample(config: dict, sample_size: int, output_path: str) -> None:
    """Download a sample from the Amfitrite Hugging Face dataset."""
    hf_config = config["amfitrite"]
    dataset_id = hf_config["hf_dataset_id"]
    cache_dir = hf_config["cache_dir"]

    logger.info(f"Loading dataset {dataset_id} from Hugging Face...")
    logger.info(f"Cache directory: {cache_dir}")

    # Load dataset (streaming=True to avoid downloading everything)
    try:
        dataset = load_dataset(dataset_id, split=hf_config["split"], streaming=True, cache_dir=cache_dir)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        raise

    # Take sample
    logger.info(f"Taking first {sample_size} samples...")
    samples = []
    for i, item in enumerate(dataset):
        if i >= sample_size:
            break
        samples.append(item)
        if i % 50 == 0:
            logger.debug(f"Downloaded {i+1}/{sample_size} samples")

    logger.info(f"Downloaded {len(samples)} samples. Converting to DataFrame...")

    # Convert to pandas DataFrame
    import pandas as pd
    df = pd.DataFrame(samples)

    # Save as Parquet
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info(f"Saved to {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)")

    # Print summary
    logger.info(f"Shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    if "label" in df.columns:
        logger.info(f"Label distribution:\n{df['label'].value_counts()}")
    if "lake_id" in df.columns:
        logger.info(f"Unique lakes: {df['lake_id'].nunique()}")
    if "acquisition_date" in df.columns:
        logger.info(f"Date range: {df['acquisition_date'].min()} to {df['acquisition_date'].max()}")


def main():
    parser = argparse.ArgumentParser(description="Download Amfitrite dataset sample")
    parser.add_argument("--config", default="configs/track_a.yaml", help="Path to track_a config")
    parser.add_argument("--sample-size", type=int, default=500, help="Number of samples to download")
    parser.add_argument("--output", default="data/raw/amfitrite/amfitrite_sample.parquet", help="Output parquet path")
    args = parser.parse_args()

    setup_logging()

    config = load_config(args.config)
    download_amfitrite_sample(config, args.sample_size, args.output)

    logger.success("Amfitrite download complete!")


if __name__ == "__main__":
    main()