from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any

import torch

from fastgrib_tiles.extractor import decode_hour_tensors
from fastgrib_tiles.packing import wave
from fastgrib_tiles.packing.tiles import TILE_SIZE, build_mercator_resample_plan

from .config import PipelineConfig
from . import torch_pack as pack


def _apply_tile_writer_env(config: PipelineConfig) -> None:
    """Sync tile writer settings used by wave.write_tile (read at import/worker spawn)."""
    os.environ["ZOOM_LEVELS"] = ",".join(str(z) for z in config.zoom_levels)
    os.environ["DATA_TILE_FORMAT"] = "WEBP"
    os.environ["DATA_TILE_WEBP_LOSSLESS"] = "1" if config.webp_lossless else "0"
    os.environ["DATA_TILE_WEBP_QUALITY"] = str(config.webp_quality)
    os.environ["DATA_TILE_WORKERS"] = str(config.tile_workers)


def run_fast_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Run decode → project → pack → write tiles for wave, wind, and current."""
    config.validate()
    _apply_tile_writer_env(config)

    hours = config.discover_hours()
    if not hours:
        raise RuntimeError(f"No forecast-hour directories found in {config.base_cache_dir}")

    config.output_root.mkdir(parents=True, exist_ok=True)
    device = config.resolved_device()
    torch_device = torch.device(device)
    products = tuple(config.products)

    started = time.perf_counter()
    projection_plan: wave.ProjectionPlan | None = None
    hour_results: list[dict[str, Any]] = []

    with ProcessPoolExecutor(
        max_workers=config.tile_workers,
        mp_context=get_context(config.process_start_method),
    ) as tile_executor:
        for hour in hours:
            hour_started = time.perf_counter()
            tensors, decode_result = decode_hour_tensors(
                config.base_cache_dir, hour, device=torch_device
            )

            if projection_plan is None:
                plan_started = time.perf_counter()
                plan_map_size = TILE_SIZE * (2 ** max(config.zoom_levels))
                projection_plan = build_mercator_resample_plan(
                    tuple(tensors["wave_mwd"].shape),
                    map_size=plan_map_size,
                    device=torch_device,
                )
                plan_seconds = time.perf_counter() - plan_started
            else:
                plan_seconds = 0.0

            project_started = time.perf_counter()
            projected, valid = pack.project_tensors_torch(tensors, projection_plan)
            project_seconds = time.perf_counter() - project_started

            product_results: dict[str, Any] = {}
            tile_batches: list[tuple[str, list[wave.SharedTileBatch], float]] = []

            for product in products:
                pack_started = time.perf_counter()
                rgba_by_zoom = pack.build_product_zoom_rgba(
                    product,
                    projected,
                    valid,
                    config.zoom_levels,
                    tile_size=TILE_SIZE,
                )
                pack_seconds = time.perf_counter() - pack_started

                submit_started = time.perf_counter()
                batches = pack.submit_all_zoom_tiles(
                    tile_executor,
                    config.output_root,
                    product,
                    hour,
                    rgba_by_zoom,
                    zoom_levels=config.zoom_levels,
                )
                submit_seconds = time.perf_counter() - submit_started
                product_results[product] = {
                    "packSeconds": pack_seconds,
                    "submitSeconds": submit_seconds,
                    "tiles": sum(batch.tile_count for batch in batches),
                }
                tile_batches.append((product, batches, submit_seconds))

            finish_started = time.perf_counter()
            for product, batches, submit_seconds in tile_batches:
                product_finish_started = time.perf_counter()
                total_tiles = sum(batch.finish() for batch in batches)
                finish_seconds = time.perf_counter() - product_finish_started
                stages = {
                    "pack": product_results[product]["packSeconds"],
                    "submitTiles": submit_seconds,
                    "finishTiles": finish_seconds,
                }
                pack.write_product_metadata(
                    config.output_root / product / hour,
                    product,
                    sum(stages.values()),
                    stages,
                    zoom_levels=config.zoom_levels,
                    tile_size=TILE_SIZE,
                    output_format="WEBP",
                )
                product_results[product]["finishSeconds"] = finish_seconds
                product_results[product]["tiles"] = total_tiles
            finish_all_seconds = time.perf_counter() - finish_started

            hour_results.append(
                {
                    "hour": hour,
                    "elapsedSeconds": time.perf_counter() - hour_started,
                    "decode": decode_result,
                    "buildProjectionPlanSeconds": plan_seconds,
                    "projectAllLayersSeconds": project_seconds,
                    "products": product_results,
                    "finishAllTilesSeconds": finish_all_seconds,
                }
            )

    elapsed = time.perf_counter() - started
    summary = {
        "elapsedSeconds": elapsed,
        "baseCacheDir": str(config.base_cache_dir),
        "outputRoot": str(config.output_root),
        "device": device,
        "hours": hours,
        "products": list(products),
        "zoomLevels": list(config.zoom_levels),
        "tileWorkers": config.tile_workers,
        "hourResults": hour_results,
    }
    summary_path = config.resolved_summary_path()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str))
    summary["summaryPath"] = str(summary_path)
    return summary
