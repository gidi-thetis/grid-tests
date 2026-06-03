from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch

from fastgrib_tiles.extractor import decode_hour_tensors
from fastgrib_tiles.packing import wave
from fastgrib_tiles.packing.tiles import TILE_SIZE, build_mercator_resample_plan

from .config import PipelineConfig
from . import torch_pack as pack


def run_fast_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Run decode → project → pack → write tiles for wave, wind, and current.

    Hours pipeline: tile encodes for hour N run in the background ThreadPool
    while hour N+1 decodes/projects/packs. All in-flight batches are drained
    at end of run.
    """
    config.validate()

    hours = config.discover_hours()
    if not hours:
        raise RuntimeError(f"No forecast-hour directories found in {config.base_cache_dir}")

    config.output_root.mkdir(parents=True, exist_ok=True)
    device = config.resolved_device()
    torch_device = torch.device(device)
    products = tuple(config.products)
    settings = pack.WebPSettings(lossless=config.webp_lossless, quality=config.webp_quality)

    started = time.perf_counter()
    projection_plan: wave.ProjectionPlan | None = None
    hour_results: list[dict[str, Any]] = []
    inflight: list[tuple[dict[str, Any], list[tuple[str, list[pack.TileBatch], float, float]]]] = []

    with ThreadPoolExecutor(max_workers=config.tile_workers) as tile_executor:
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
            hour_batches: list[tuple[str, list[pack.TileBatch], float, float]] = []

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
                    settings=settings,
                )
                submit_seconds = time.perf_counter() - submit_started
                product_results[product] = {
                    "packSeconds": pack_seconds,
                    "submitSeconds": submit_seconds,
                    "tiles": sum(batch.tile_count for batch in batches),
                }
                hour_batches.append((product, batches, pack_seconds, submit_seconds))

            hour_record: dict[str, Any] = {
                "hour": hour,
                "decode": decode_result,
                "buildProjectionPlanSeconds": plan_seconds,
                "projectAllLayersSeconds": project_seconds,
                "products": product_results,
                "submitElapsedSeconds": time.perf_counter() - hour_started,
            }
            hour_results.append(hour_record)
            inflight.append((hour_record, hour_batches))

        # Drain all in-flight tile encodes
        drain_started = time.perf_counter()
        for hour_record, hour_batches in inflight:
            hour_finish_started = time.perf_counter()
            for product, batches, pack_seconds, submit_seconds in hour_batches:
                product_finish_started = time.perf_counter()
                total_tiles = sum(batch.finish() for batch in batches)
                finish_seconds = time.perf_counter() - product_finish_started
                stages = {
                    "pack": pack_seconds,
                    "submitTiles": submit_seconds,
                    "finishTiles": finish_seconds,
                }
                pack.write_product_metadata(
                    config.output_root / product / hour_record["hour"],
                    product,
                    sum(stages.values()),
                    stages,
                    zoom_levels=config.zoom_levels,
                    tile_size=TILE_SIZE,
                    output_format="WEBP",
                )
                hour_record["products"][product]["finishSeconds"] = finish_seconds
                hour_record["products"][product]["tiles"] = total_tiles
            hour_record["finishAllTilesSeconds"] = time.perf_counter() - hour_finish_started
        drain_seconds = time.perf_counter() - drain_started

    elapsed = time.perf_counter() - started
    summary = {
        "elapsedSeconds": elapsed,
        "drainSeconds": drain_seconds,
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
