from __future__ import annotations

import argparse
import os
from pathlib import Path

from .parse import hours, products, zoom_levels


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--base-cache-dir",
        type=Path,
        default=Path(os.getenv("BASE_CACHE_DIR", "s3_downloads/2026-06-02_00_00_00")),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(os.getenv("COMBINED_OUTPUT_ROOT", "output/combined_fastgrib_pipeline_tiles")),
    )
    parser.add_argument("--hours", default=os.getenv("FORECAST_HOURS", ""))
    parser.add_argument("--max-hours", type=int, default=int(os.getenv("MAX_HOURS", "5")))
    parser.add_argument(
        "--products",
        type=products,
        default=products(os.getenv("PIPELINE_PRODUCTS", "wave,wind,current")),
    )
    parser.add_argument("--device", default=os.getenv("PIPELINE_DEVICE"))
    parser.add_argument(
        "--tile-workers",
        type=int,
        default=int(os.getenv("DATA_TILE_WORKERS", str(os.cpu_count() or 8))),
    )
    parser.add_argument(
        "--process-start-method",
        choices=("fork", "spawn"),
        default=os.getenv("PROCESS_START_METHOD", "fork"),
    )
    parser.add_argument(
        "--zoom-levels",
        type=zoom_levels,
        default=zoom_levels(os.getenv("ZOOM_LEVELS", "2,3,4")),
    )
    parser.add_argument("--webp-quality", type=int, default=int(os.getenv("DATA_TILE_WEBP_QUALITY", "70")))
    parser.add_argument(
        "--webp-lossless",
        action="store_true",
        default=os.getenv("DATA_TILE_WEBP_LOSSLESS", "0") == "1",
    )
    parser.add_argument("--summary", type=Path, default=None)
