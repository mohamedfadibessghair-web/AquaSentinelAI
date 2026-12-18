#!/usr/bin/env python
"""
Download NASA CAML (Cyanobacteria Aggregated Manual Labels) dataset from SeaBASS.

Usage:
    python scripts/download_caml.py --output data/raw/caml/caml.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import requests
import yaml
from loguru import logger


def setup_logging():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")


def load_config(config_path: str = "configs/track_a.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def download_caml(config: dict, output_path: str) -> None:
    """Download CAML dataset from SeaBASS."""
    caml_config = config["caml"]
    url = caml_config["source_url"]
    output_path = Path(output_path)

    logger.info(f"Downloading CAML dataset from SeaBASS...")
    logger.info(f"Source: {url}")

    # SeaBASS data access - try the catalog/cmr endpoint
    # The actual data files are typically at:
    # https://cmr.earthdata.nasa.gov/virtual-directory/collections/C2896484540-OB_DAAC/

    # Try to find the CSV file
    cmr_base = "https://cmr.earthdata.nasa.gov/virtual-directory/collections/C2896484540-OB_DAAC"

    # List files first
    try:
        response = requests.get(cmr_base + "/", timeout=30)
        response.raise_for_status()
        logger.debug(f"CMR directory listing received ({len(response.text)} chars)")
    except Exception as e:
        logger.warning(f"Could not list CMR directory: {e}")

    # Try direct CSV download (common pattern for SeaBASS)
    csv_url = cmr_base + "/CAML_DATA.csv"
    logger.info(f"Attempting download from: {csv_url}")

    try:
        response = requests.get(csv_url, timeout=60, stream=True)
        response.raise_for_status()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        logger.info(f"Downloaded to {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)")

    except Exception as e:
        logger.error(f"Direct CSV download failed: {e}")
        logger.info("Trying alternative: SeaBASS API...")

        # Alternative: SeaBASS search API
        seabass_url = "https://seabass.gsfc.nasa.gov/api/search"
        params = {
            "experiment": "CAML",
            "format": "csv"
        }
        try:
            response = requests.get(seabass_url, params=params, timeout=60)
            response.raise_for_status()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                f.write(response.text)
            logger.info(f"Downloaded via SeaBASS API to {output_path}")
        except Exception as e2:
            logger.error(f"SeaBASS API also failed: {e2}")
            logger.error("Manual download may be required from https://seabass.gsfc.nasa.gov/experiment/CAML")
            raise

    # Parse and inspect
    logger.info("Parsing downloaded CSV...")
    try:
        # SeaBASS files often have metadata headers
        df = pd.read_csv(output_path, comment="#", low_memory=False)
        logger.info(f"Shape: {df.shape}")
        logger.info(f"Columns: {list(df.columns)}")
        logger.info(f"First 5 rows:\n{df.head()}")

        # Check key columns
        key_cols = caml_config["key_columns"]
        for col in key_cols:
            matches = [c for c in df.columns if col.lower() in c.lower()]
            if matches:
                logger.info(f"Found '{col}' as: {matches}")
            else:
                logger.warning(f"Column '{col}' not found in data")

    except Exception as e:
        logger.error(f"Failed to parse CSV: {e}")
        # Try reading with different parameters
        try:
            df = pd.read_csv(output_path, sep=None, engine="python", comment="#")
            logger.info(f"Parsed with auto-sep: {df.shape}")
        except Exception as e2:
            logger.error(f"All parsing attempts failed: {e2}")


def main():
    parser = argparse.ArgumentParser(description="Download CAML dataset from NASA SeaBASS")
    parser.add_argument("--config", default="configs/track_a.yaml", help="Path to track_a config")
    parser.add_argument("--output", default="data/raw/caml/caml.csv", help="Output CSV path")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    download_caml(config, args.output)
    logger.success("CAML download complete!")


if __name__ == "__main__":
    main()