from __future__ import annotations

import argparse
from pathlib import Path


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-cache-dir", type=Path, default=Path("s3_downloads/2026-06-02_00_00_00"))
    parser.add_argument("--hours", default="f000")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=Path("logs/fastgrib_smoke.json"))
    parser.add_argument("--summaries", action="store_true")
