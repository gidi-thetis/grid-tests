from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

import sys
from pathlib import Path

from fastgrib_tiles.packing import vector, wave

_DEMO_DIR = Path(__file__).resolve().parent
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))
import combined_project_once_demo as base  # noqa: E402


OUTPUT_ROOT = Path(os.getenv("COMBINED_OUTPUT_ROOT", "output/combined_torch_pack_batched_tiles_demo"))
TILE_WORKERS = max(1, int(os.getenv("DATA_TILE_WORKERS", str(os.cpu_count() or 8))))
PROCESS_START_METHOD = os.getenv("PROCESS_START_METHOD", "fork")
DEVICE = wave.DEVICE


def layers_for_resample(arrays: list[np.ndarray]) -> list[np.ndarray]:
    """Convert wave direction to sin/cos components before bilinear resampling."""
    mwd, swh, wind_u, wind_v, current_u, current_v = arrays
    east, north = wave.wave_direction_to_components(mwd)
    return [east, north, swh, wind_u, wind_v, current_u, current_v]


RESAMPLE_LAYER_ORDER = (
    "wave_east",
    "wave_north",
    "wave_swh",
    "wind_10u",
    "wind_10v",
    "current_u",
    "current_v",
)


def project_arrays_torch(
    arrays: list[np.ndarray], projection_plan: wave.ProjectionPlan
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Resample all layers onto Web Mercator and keep projected grids on DEVICE."""
    from fastgrib_tiles.packing import tiles

    return tiles.resample_latlon_layers(
        layers_for_resample(arrays),
        projection_plan,
        device=DEVICE,
        return_tensors=True,
    )


def encode_range_torch(values: torch.Tensor, vmin: float, vmax: float) -> torch.Tensor:
    normalized = torch.clamp((values - vmin) / (vmax - vmin), 0.0, 1.0)
    encoded = torch.round(normalized * 255.0).to(torch.uint8)
    return torch.where(torch.isfinite(values), encoded, torch.zeros_like(encoded))


def encode_signed_unit_torch(values: torch.Tensor) -> torch.Tensor:
    normalized = torch.clamp((values + 1.0) * 0.5, 0.0, 1.0)
    encoded = torch.round(normalized * 255.0).to(torch.uint8)
    return torch.where(torch.isfinite(values), encoded, torch.zeros_like(encoded))


def pack_wave_torch(east: torch.Tensor, north: torch.Tensor, height: torch.Tensor, valid: torch.Tensor) -> np.ndarray:
    rgba = torch.zeros((*east.shape, 4), device=DEVICE, dtype=torch.uint8)
    rgba[..., 0] = encode_signed_unit_torch(east)
    rgba[..., 1] = encode_signed_unit_torch(north)
    rgba[..., 2] = encode_range_torch(height, wave.WAVE_HEIGHT_MIN, wave.WAVE_HEIGHT_MAX)
    rgba[..., 3] = (valid & torch.isfinite(east) & torch.isfinite(north) & torch.isfinite(height)).to(
        torch.uint8
    ) * 255
    return rgba.cpu().numpy()


def pack_vector_torch(east: torch.Tensor, north: torch.Tensor, valid: torch.Tensor, product: str) -> np.ndarray:
    config = vector.PRODUCTS[product]
    speed = torch.sqrt(east * east + north * north)
    rgba = torch.zeros((*east.shape, 4), device=DEVICE, dtype=torch.uint8)
    rgba[..., 0] = encode_range_torch(east, config.component_min, config.component_max)
    rgba[..., 1] = encode_range_torch(north, config.component_min, config.component_max)
    rgba[..., 2] = encode_range_torch(speed, config.speed_min, config.speed_max)
    rgba[..., 3] = (valid & torch.isfinite(east) & torch.isfinite(north)).to(torch.uint8) * 255
    return rgba.cpu().numpy()


def resize_rgba(image_data: np.ndarray, target_zoom: int) -> np.ndarray:
    target_size = wave.TILE_SIZE * (2**target_zoom)
    image = Image.fromarray(np.ascontiguousarray(image_data), mode="RGBA")
    resized = image.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized)


def submit_all_zoom_tiles(
    tile_executor: ProcessPoolExecutor,
    product: str,
    hour: str,
    rgba: np.ndarray,
) -> list[wave.SharedTileBatch]:
    output_dir = OUTPUT_ROOT / product / hour
    output_dir.mkdir(parents=True, exist_ok=True)
    batches: list[wave.SharedTileBatch] = []
    for zoom in sorted(wave.ZOOM_LEVELS, reverse=True):
        zoom_image = rgba if zoom == wave.MAX_ZOOM_LEVEL else resize_rgba(rgba, zoom)
        batches.append(wave.submit_zoom_tiles(tile_executor, zoom_image, zoom, output_dir))
    return batches


def write_product_metadata(output_dir: Path, product: str, elapsed: float, stages: dict[str, float]) -> None:
    metadata = {
        "product": product,
        "description": "Torch-pack and batched tile-submit demo output.",
        "format": wave.OUTPUT_FORMAT.lower(),
        "tileSize": wave.TILE_SIZE,
        "zoomLevels": list(wave.ZOOM_LEVELS),
        "elapsedSeconds": elapsed,
        "stageTimesSeconds": stages,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))


def process_hour(
    hour: str,
    projection_plan: wave.ProjectionPlan | None,
    tile_executor: ProcessPoolExecutor,
) -> tuple[wave.ProjectionPlan, dict[str, Any]]:
    started = time.perf_counter()

    scan_started = time.perf_counter()
    layers = base.scan_hour_once(hour)
    scan_seconds = time.perf_counter() - scan_started

    decode_result = base.decode_hour_to_cache(hour, layers)

    arrays, load_seconds = base.load_cached_arrays(hour)
    if projection_plan is None:
        plan_started = time.perf_counter()
        projection_plan = wave.build_projection_plan(arrays["wave_mwd"].shape)
        plan_seconds = time.perf_counter() - plan_started
    else:
        plan_seconds = 0.0

    project_started = time.perf_counter()
    projected_list, valid = project_arrays_torch(
        [arrays[layer_id] for layer_id in base.LAYER_ORDER], projection_plan
    )
    projected = dict(zip(RESAMPLE_LAYER_ORDER, projected_list, strict=True))
    project_seconds = time.perf_counter() - project_started

    pack_results: dict[str, Any] = {}
    tile_batches: list[tuple[str, list[wave.SharedTileBatch], float]] = []
    product_defs = {
        "wave": ("wave_east", "wave_north", "wave_swh"),
        "wind": ("wind_10u", "wind_10v"),
        "current": ("current_u", "current_v"),
    }
    for product, layer_ids in product_defs.items():
        pack_started = time.perf_counter()
        if product == "wave":
            rgba = pack_wave_torch(
                projected[layer_ids[0]], projected[layer_ids[1]], projected[layer_ids[2]], valid
            )
        else:
            rgba = pack_vector_torch(projected[layer_ids[0]], projected[layer_ids[1]], valid, product)
        pack_seconds = time.perf_counter() - pack_started

        submit_started = time.perf_counter()
        batches = submit_all_zoom_tiles(tile_executor, product, hour, rgba)
        submit_seconds = time.perf_counter() - submit_started
        pack_results[product] = {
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
            "pack": pack_results[product]["packSeconds"],
            "submitTiles": submit_seconds,
            "finishTiles": finish_seconds,
        }
        write_product_metadata(
            OUTPUT_ROOT / product / hour,
            product,
            sum(stages.values()),
            stages,
        )
        pack_results[product]["finishSeconds"] = finish_seconds
        pack_results[product]["tiles"] = total_tiles
    finish_all_seconds = time.perf_counter() - finish_started

    return projection_plan, {
        "hour": hour,
        "elapsedSeconds": time.perf_counter() - started,
        "scanSeconds": scan_seconds,
        "decode": decode_result,
        "arrayLoadSeconds": load_seconds,
        "buildProjectionPlanSeconds": plan_seconds,
        "projectAllLayersSeconds": project_seconds,
        "products": pack_results,
        "finishAllTilesSeconds": finish_all_seconds,
    }


def main() -> None:
    started = time.perf_counter()
    hours = base.discover_hours()
    if not hours:
        raise RuntimeError(f"No forecast-hour directories found in {base.BASE_CACHE_DIR}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    base.DECODE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Input cache: {base.BASE_CACHE_DIR}", flush=True)
    print(f"Decoded cache: {base.DECODE_CACHE_DIR}", flush=True)
    print(f"Output root: {OUTPUT_ROOT}", flush=True)
    print(f"Hours: {', '.join(hours)}", flush=True)
    print(f"Decode workers: {base.DECODE_WORKERS}, tile workers: {TILE_WORKERS}", flush=True)

    projection_plan: wave.ProjectionPlan | None = None
    hour_results = []
    with ProcessPoolExecutor(
        max_workers=TILE_WORKERS, mp_context=get_context(PROCESS_START_METHOD)
    ) as tile_executor:
        for hour in hours:
            projection_plan, result = process_hour(hour, projection_plan, tile_executor)
            hour_results.append(result)
            products = result["products"]
            print(
                f"{hour}: total={result['elapsedSeconds']:.3f}s scan={result['scanSeconds']:.3f}s "
                f"decode={result['decode']['elapsedSeconds']:.3f}s load={result['arrayLoadSeconds']:.3f}s "
                f"projectAll={result['projectAllLayersSeconds']:.3f}s "
                f"pack={sum(p['packSeconds'] for p in products.values()):.3f}s "
                f"submit={sum(p['submitSeconds'] for p in products.values()):.3f}s "
                f"finishTiles={result['finishAllTilesSeconds']:.3f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    summary = {
        "elapsedSeconds": elapsed,
        "hours": hours,
        "decodeWorkers": base.DECODE_WORKERS,
        "tileWorkers": TILE_WORKERS,
        "hourResults": hour_results,
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str))
    print(f"Total elapsed: {elapsed:.3f}s", flush=True)
    print(f"Wrote summary: {OUTPUT_ROOT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
