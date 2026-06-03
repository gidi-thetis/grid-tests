from __future__ import annotations

import json
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context, shared_memory
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fastgrib_tiles.packing import tiles as base


BASE_CACHE_DIR = Path(os.getenv("BASE_CACHE_DIR", "s3_downloads/2026-06-02_00_00_00"))
OUTPUT_ROOT = Path(os.getenv("DATA_FORECAST_OUTPUT_DIR", "output/data_tiles_wave_forecast"))
HOURS = tuple(
    hour.strip()
    for hour in os.getenv("FORECAST_HOURS", "").split(",")
    if hour.strip()
)
ZOOM_LEVELS = base.ZOOM_LEVELS
MAX_ZOOM_LEVEL = base.MAX_ZOOM_LEVEL
TILE_SIZE = base.TILE_SIZE
TILE_WORKERS = max(1, int(os.getenv("DATA_TILE_WORKERS", str(os.cpu_count() or 8))))
PROCESS_START_METHOD = os.getenv("PROCESS_START_METHOD", "fork")
DEVICE = base.DEVICE


ProjectionPlan = base.MercatorResamplePlan


@dataclass
class SharedTileBatch:
    shm: shared_memory.SharedMemory
    futures: list[Future[None]]
    tile_count: int

    def finish(self) -> int:
        try:
            for future in self.futures:
                future.result()
            return self.tile_count
        finally:
            self.shm.close()
            self.shm.unlink()


def discover_hours() -> list[str]:
    if HOURS:
        return list(HOURS)
    return sorted(path.name for path in BASE_CACHE_DIR.glob("f*") if path.is_dir())


def build_projection_plan(shape: tuple[int, int]) -> ProjectionPlan:
    return base.build_mercator_resample_plan(shape, device=DEVICE)


def project_with_plan(
    arrays: list[np.ndarray], plan: ProjectionPlan
) -> tuple[list[np.ndarray], np.ndarray]:
    return base.resample_latlon_layers(arrays, plan)


def pack_rgba(projected_arrays: list[np.ndarray], valid_mask: np.ndarray) -> np.ndarray:
    rgba = np.zeros((*projected_arrays[0].shape, 4), dtype=np.uint8)
    combined_valid = valid_mask.copy()
    for layer, values in zip(base.CHANNEL_SPECS, projected_arrays, strict=True):
        packed, valid = base.pack_channel(values, layer["min"], layer["max"])
        rgba[..., base.CHANNEL_INDEX[layer["channel"]]] = packed
        combined_valid &= valid
    rgba[..., 3] = combined_valid.astype(np.uint8) * 255
    return rgba


def resize_rgba(image_data: np.ndarray, target_zoom: int) -> np.ndarray:
    target_size = TILE_SIZE * (2**target_zoom)
    image = Image.fromarray(np.ascontiguousarray(image_data), mode="RGBA")
    resized = image.resize((target_size, target_size), resample=Image.Resampling.NEAREST)
    return np.asarray(resized)


def submit_zoom_tiles(
    executor: ProcessPoolExecutor, image_data: np.ndarray, zoom: int, output_dir: Path
) -> SharedTileBatch:
    image_data = np.ascontiguousarray(image_data)
    shm = shared_memory.SharedMemory(create=True, size=image_data.nbytes)
    shared_image = np.ndarray(image_data.shape, dtype=image_data.dtype, buffer=shm.buf)
    np.copyto(shared_image, image_data)
    tile_count_axis = 2**zoom
    jobs = [
        (
            shm.name,
            image_data.shape,
            image_data.dtype.name,
            zoom,
            x_tile,
            y_tile,
            str(output_dir),
        )
        for x_tile in range(tile_count_axis)
        for y_tile in range(tile_count_axis)
    ]
    futures = [executor.submit(base.write_tile, job) for job in jobs]
    return SharedTileBatch(shm=shm, futures=futures, tile_count=len(jobs))


def write_hour_metadata(
    output_dir: Path,
    selected_layers: list[base.SelectedLayer],
    elapsed: float,
    stage_times: dict[str, float],
    tile_counts: dict[int, int],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "product": "wave_current_height_rgba_uint8",
        "description": "RGBA data tiles: R=current u, G=current v, B=significant wave height, A=valid mask.",
        "format": base.OUTPUT_FORMAT.lower(),
        "tileSize": TILE_SIZE,
        "zoomLevels": list(ZOOM_LEVELS),
        "tileCounts": {str(zoom): count for zoom, count in tile_counts.items()},
        "elapsedSeconds": elapsed,
        "stageTimesSeconds": stage_times,
        "channels": [
            {
                "channel": layer.spec["channel"],
                "id": layer.spec["id"],
                "units": layer.spec["units"],
                "min": layer.spec["min"],
                "max": layer.spec["max"],
                "decode": f"value = channel / 255 * ({layer.spec['max']} - {layer.spec['min']}) + {layer.spec['min']}",
                "sourceFile": layer.grib_path.name,
                "messageNumber": layer.message_number,
                "metadata": layer.metadata,
            }
            for layer in selected_layers
        ],
        "alpha": {"decode": "valid = alpha > 0"},
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))


def process_hour(
    hour: str, projection_plan: ProjectionPlan | None, executor: ProcessPoolExecutor
) -> tuple[ProjectionPlan, dict[str, object]]:
    started = time.perf_counter()
    input_dir = BASE_CACHE_DIR / hour
    output_dir = OUTPUT_ROOT / hour
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_started = time.perf_counter()
    selected_layers = base.select_layers(input_dir)
    select_sec = time.perf_counter() - selected_started

    load_started = time.perf_counter()
    arrays = [base.load_layer(layer) for layer in selected_layers]
    load_sec = time.perf_counter() - load_started

    shape = arrays[0].shape
    if projection_plan is None:
        plan_started = time.perf_counter()
        projection_plan = build_projection_plan(shape)
        plan_sec = time.perf_counter() - plan_started
    else:
        plan_sec = 0.0

    project_started = time.perf_counter()
    projected_arrays, projected_valid = project_with_plan(arrays, projection_plan)
    project_sec = time.perf_counter() - project_started

    pack_started = time.perf_counter()
    rgba = pack_rgba(projected_arrays, projected_valid)
    pack_sec = time.perf_counter() - pack_started

    tile_counts: dict[int, int] = {}
    tile_started = time.perf_counter()
    batches: list[SharedTileBatch] = []
    for zoom in sorted(ZOOM_LEVELS, reverse=True):
        if zoom == MAX_ZOOM_LEVEL:
            zoom_image = rgba
        else:
            zoom_image = resize_rgba(rgba, zoom)
        batches.append(submit_zoom_tiles(executor, zoom_image, zoom, output_dir))
    for zoom, batch in zip(sorted(ZOOM_LEVELS, reverse=True), batches, strict=True):
        tile_counts[zoom] = batch.finish()
    tile_sec = time.perf_counter() - tile_started

    elapsed = time.perf_counter() - started
    stage_times = {
        "select": select_sec,
        "load": load_sec,
        "buildProjectionPlan": plan_sec,
        "project": project_sec,
        "pack": pack_sec,
        "tileWrite": tile_sec,
    }
    write_hour_metadata(output_dir, selected_layers, elapsed, stage_times, tile_counts)
    return projection_plan, {
        "hour": hour,
        "elapsed": elapsed,
        "stageTimes": stage_times,
        "tiles": sum(tile_counts.values()),
        "outputDir": str(output_dir),
    }


def main() -> None:
    started = time.perf_counter()
    hours = discover_hours()
    if not hours:
        raise RuntimeError(f"No cached forecast-hour directories found in {BASE_CACHE_DIR}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Input cache: {BASE_CACHE_DIR}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Hours: {', '.join(hours)}")
    print(f"Format: {base.OUTPUT_FORMAT} lossless={base.WEBP_LOSSLESS}")
    print(f"Tile workers: {TILE_WORKERS}")
    print(f"Device: {DEVICE}")

    projection_plan: ProjectionPlan | None = None
    results: list[dict[str, object]] = []
    with ProcessPoolExecutor(
        max_workers=TILE_WORKERS, mp_context=get_context(PROCESS_START_METHOD)
    ) as executor:
        for hour in hours:
            projection_plan, result = process_hour(hour, projection_plan, executor)
            results.append(result)
            stages = result["stageTimes"]
            assert isinstance(stages, dict)
            print(
                f"{hour}: elapsed={result['elapsed']:.3f}s, "
                f"tiles={result['tiles']}, "
                f"load={stages['load']:.3f}s, "
                f"project={stages['project']:.3f}s, "
                f"tileWrite={stages['tileWrite']:.3f}s"
            )

    elapsed = time.perf_counter() - started
    total_tiles = sum(int(result["tiles"]) for result in results)
    summary = {
        "hours": hours,
        "elapsedSeconds": elapsed,
        "totalTiles": total_tiles,
        "results": results,
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Total tiles: {total_tiles}")
    print(f"Total elapsed: {elapsed:.3f}s")
    print(f"Average per hour: {elapsed / len(hours):.3f}s")


if __name__ == "__main__":
    main()
