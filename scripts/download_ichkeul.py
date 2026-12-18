#!/usr/bin/env python
"""
Download Sentinel-2 L2A imagery for Lac Ichkeul from Microsoft Planetary Computer.

Usage:
    python scripts/download_ichkeul.py --max-items 10 --output-dir data/raw/ichkeul
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import planetary_computer
import pystac_client
import yaml
from loguru import logger
from odc.stac import stac_load
import xarray as xr


def setup_logging():
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")


def load_config(config_path: str = "configs/track_b.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def search_ichkeul_items(config: dict, max_items: int = 10):
    """Search for Sentinel-2 L2A items over Ichkeul via Planetary Computer STAC."""
    pc_config = config["planetary_computer"]
    ichkeul_config = config["ichkeul"]

    logger.info(f"Connecting to Planetary Computer STAC: {pc_config['catalog_url']}")
    catalog = pystac_client.Client.open(pc_config["catalog_url"])

    # Search parameters
    bbox = ichkeul_config["bbox"]
    date_range = f"{ichkeul_config['date_range']['start']}/{ichkeul_config['date_range']['end']}"
    cloud_cover = ichkeul_config["max_cloud_cover"]

    logger.info(f"Searching: bbox={bbox}, dates={date_range}, max_cloud={cloud_cover}%")

    search = catalog.search(
        collections=[pc_config["collection"]],
        bbox=bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": cloud_cover}},
        max_items=max_items,
    )

    items = list(search.items())
    logger.info(f"Found {len(items)} items")

    # Sign items for Azure Blob access
    signed_items = [planetary_computer.sign(item).to_dict() for item in items]
    return signed_items


def download_items(items: list, config: dict, output_dir: str, assets: list = None) -> list:
    """Download selected assets for each item using odc-stac/stac_load."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pc_config = config["planetary_computer"]
    if assets is None:
        assets = pc_config["assets"]

    downloaded_paths = []

    for i, item in enumerate(items):
        item_id = item["id"]
        logger.info(f"[{i+1}/{len(items)}] Processing {item_id}")

        # Create item-specific directory
        item_dir = output_dir / item_id
        item_dir.mkdir(exist_ok=True)

        try:
            # Load data with odc-stac (lazy, dask-backed)
            # We'll load a subset first to verify, then save selected bands
            ds = stac_load(
                [item],
                bands=assets,
                resolution=10,  # 10m for all bands (resamples 20m bands)
                chunks={"x": 512, "y": 512, "time": 1},
                dtype="uint16",
                patch_url=planetary_computer.sign,
            )

            # Save each band as Cloud Optimized GeoTIFF (COG)
            for band in assets:
                if band in ds.data_vars:
                    band_data = ds[band]
                    # Squeeze time dimension (single time per item)
                    band_data = band_data.squeeze("time", drop=True)

                    output_path = item_dir / f"{item_id}_{band}.tif"
                    band_data.rio.to_raster(
                        output_path,
                        driver="COG",
                        compress="deflate",
                        tiled=True,
                        blockxsize=256,
                        blockysize=256,
                    )
                    downloaded_paths.append(str(output_path))
                    logger.debug(f"  Saved {band} to {output_path}")

            # Also save metadata
            import json
            meta_path = item_dir / f"{item_id}_metadata.json"
            with open(meta_path, "w") as f:
                # Keep only essential metadata
                meta = {
                    "id": item["id"],
                    "datetime": item["properties"]["datetime"],
                    "bbox": item["bbox"],
                    "geometry": item["geometry"],
                    "eo:cloud_cover": item["properties"].get("eo:cloud_cover"),
                    "sentinel:product_id": item["properties"].get("sentinel:product_id"),
                }
                json.dump(meta, f, indent=2, default=str)

            logger.info(f"  Completed {item_id} ({len(assets)} bands)")

        except Exception as e:
            logger.error(f"  Failed to process {item_id}: {e}")
            continue

    return downloaded_paths


def main():
    parser = argparse.ArgumentParser(description="Download Sentinel-2 L2A for Ichkeul from Planetary Computer")
    parser.add_argument("--config", default="configs/track_b.yaml", help="Path to track_b config")
    parser.add_argument("--max-items", type=int, default=10, help="Maximum items to download")
    parser.add_argument("--output-dir", default="data/raw/ichkeul", help="Output directory")
    parser.add_argument("--assets", nargs="+", default=None, help="Specific assets to download (default: all from config)")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    logger.info("=" * 60)
    logger.info("ICHKEUL SENTINEL-2 DOWNLOAD - PLANETARY COMPUTER")
    logger.info("=" * 60)

    # Search
    items = search_ichkeul_items(config, max_items=args.max_items)

    if not items:
        logger.warning("No items found! Check search parameters.")
        return

    # Print summary
    logger.info("\nItems to download:")
    for item in items:
        dt = item["properties"]["datetime"]
        cloud = item["properties"].get("eo:cloud_cover", "N/A")
        logger.info(f"  {item['id']} | {dt} | Cloud: {cloud}%")

    # Download
    logger.info("\nStarting download...")
    downloaded = download_items(items, config, args.output_dir, assets=args.assets)

    logger.success(f"\nDownload complete! {len(downloaded)} files saved to {args.output_dir}")


if __name__ == "__main__":
    main()