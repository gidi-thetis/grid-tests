from __future__ import annotations

import argparse
import os
from pathlib import Path

from fastgrib_tiles.pipeline import PipelineConfig, run_fast_pipeline

from . import tiles_args
from .parse import hours


def _config_from_args(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        base_cache_dir=Path(args.base_cache_dir),
        output_root=Path(args.output),
        hours=hours(args.hours),
        max_hours=args.max_hours,
        products=args.products,
        device=args.device,
        tile_workers=max(1, args.tile_workers or (os.cpu_count() or 8)),
        process_start_method=args.process_start_method,
        zoom_levels=args.zoom_levels,
        webp_quality=args.webp_quality,
        webp_lossless=args.webp_lossless,
        summary_path=args.summary,
    )


def run(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    hour_list = config.discover_hours()
    print(f"cache={config.base_cache_dir} output={config.output_root} hours={','.join(hour_list)}")

    summary = run_fast_pipeline(config)

    for result in summary["hourResults"]:
        products = result["products"]
        print(
            f"{result['hour']}: submit={result['submitElapsedSeconds']:.3f}s "
            f"decode={result['decode']['elapsedSeconds']:.3f}s "
            f"pack={sum(p['packSeconds'] for p in products.values()):.3f}s"
        )
    print(
        f"done {summary['elapsedSeconds']:.3f}s "
        f"(drain {summary['drainSeconds']:.3f}s) → {summary['summaryPath']}"
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="FastGRIB tile pipeline")
    tiles_args.add_arguments(parser)
    raise SystemExit(run(parser.parse_args()))
