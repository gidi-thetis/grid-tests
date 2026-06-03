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
OUTPUT_ROOT = Path(os.getenv("DATA_FORECAST_OUTPUT_DIR", "output/data_tiles_wave_sincos_q70"))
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

OUTPUT_FORMAT = os.getenv("DATA_TILE_FORMAT", "WEBP").upper()
WEBP_LOSSLESS = os.getenv("DATA_TILE_WEBP_LOSSLESS", "0") == "1"
WEBP_QUALITY = int(os.getenv("DATA_TILE_WEBP_QUALITY", "70"))
WEBP_METHOD = int(os.getenv("DATA_TILE_WEBP_METHOD", "0"))
WAVE_HEIGHT_MIN = float(os.getenv("WAVE_HEIGHT_MIN", "0.0"))
WAVE_HEIGHT_MAX = float(os.getenv("WAVE_HEIGHT_MAX", "20.0"))


@dataclass(frozen=True)
class LayerRef:
    id: str
    grib_path: Path
    message_number: int
    metadata: dict[str, str]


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


def selector_matches(message: object, selector: dict[str, str]) -> bool:
    for key, expected in selector.items():
        if str(getattr(message, key, "")) != expected:
            return False
    return True


def select_wave_layers(input_dir: Path) -> list[LayerRef]:
    specs = [
        ("wave_direction", {"shortName": "mwd"}),
        ("wave_height", {"shortName": "swh"}),
    ]
    selected: list[LayerRef] = []
    remaining = list(specs)
    for grib_path in sorted(input_dir.glob("*.grib2")):
        import pygrib

        grib_file = pygrib.open(str(grib_path))
        try:
            for message_number in range(1, int(grib_file.messages) + 1):
                message = grib_file.message(message_number)
                for spec in list(remaining):
                    layer_id, selector = spec
                    if selector_matches(message, selector):
                        selected.append(
                            LayerRef(
                                id=layer_id,
                                grib_path=grib_path,
                                message_number=message_number,
                                metadata=base.message_metadata(message),
                            )
                        )
                        remaining.remove(spec)
                        break
        finally:
            grib_file.close()
    if remaining:
        raise RuntimeError(f"Missing required layer(s): {', '.join(name for name, _ in remaining)}")
    return selected


def load_layer(layer: LayerRef) -> np.ndarray:
    import pygrib

    grib_file = pygrib.open(str(layer.grib_path))
    try:
        message = grib_file.message(layer.message_number)
        return base.message_to_float32(message)
    finally:
        grib_file.close()


def build_projection_plan(shape: tuple[int, int]) -> ProjectionPlan:
    return base.build_mercator_resample_plan(shape, device=DEVICE)


def wave_direction_to_components(direction_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    theta = np.deg2rad(direction_deg.astype(np.float32, copy=False) + 180.0)
    return np.sin(theta), np.cos(theta)


COMBINED_LAYER_ORDER = (
    "wave_east",
    "wave_north",
    "wave_swh",
    "wind_10u",
    "wind_10v",
    "current_u",
    "current_v",
)


def project_arrays(
    arrays: list[np.ndarray],
    plan: ProjectionPlan,
    *,
    product: str | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    if len(arrays) == 6:
        mwd, swh, wind_u, wind_v, current_u, current_v = arrays
        east, north = wave_direction_to_components(mwd)
        return base.resample_latlon_layers(
            [east, north, swh, wind_u, wind_v, current_u, current_v], plan
        )
    if len(arrays) != 2:
        raise ValueError(f"expected 2 or 6 layers, got {len(arrays)}")
    if product == "wave":
        direction_deg, height = arrays
        east, north = wave_direction_to_components(direction_deg)
        return base.resample_latlon_layers([east, north, height], plan)
    if product == "vector":
        return base.resample_latlon_layers(arrays, plan)
    raise ValueError("product must be 'wave' or 'vector' when projecting two layers")


def encode_signed_unit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip((values + 1.0) * 0.5, 0.0, 1.0)
    out = np.zeros(values.shape, dtype=np.uint8)
    valid = np.isfinite(values)
    out[valid] = np.rint(clipped[valid] * 255.0).astype(np.uint8)
    return out


def encode_height(values: np.ndarray) -> np.ndarray:
    clipped = np.clip((values - WAVE_HEIGHT_MIN) / (WAVE_HEIGHT_MAX - WAVE_HEIGHT_MIN), 0.0, 1.0)
    out = np.zeros(values.shape, dtype=np.uint8)
    valid = np.isfinite(values)
    out[valid] = np.rint(clipped[valid] * 255.0).astype(np.uint8)
    return out


def pack_sincos_rgba(east: np.ndarray, north: np.ndarray, height: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    valid = valid_mask & np.isfinite(east) & np.isfinite(north) & np.isfinite(height)
    rgba = np.zeros((*east.shape, 4), dtype=np.uint8)
    rgba[..., 0] = encode_signed_unit(east)
    rgba[..., 1] = encode_signed_unit(north)
    rgba[..., 2] = encode_height(height)
    rgba[..., 3] = valid.astype(np.uint8) * 255
    return rgba


def resize_rgba(image_data: np.ndarray, target_zoom: int) -> np.ndarray:
    target_size = TILE_SIZE * (2**target_zoom)
    image = Image.fromarray(np.ascontiguousarray(image_data), mode="RGBA")
    resized = image.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized)


def write_tile(args: tuple[str, tuple[int, ...], str, int, int, int, str]) -> None:
    shm_name, shape, dtype_name, zoom, x_tile, y_tile, output_dir_name = args
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        image_data = np.ndarray(shape, dtype=np.dtype(dtype_name), buffer=shm.buf)
        tile = image_data[
            y_tile * TILE_SIZE : (y_tile + 1) * TILE_SIZE,
            x_tile * TILE_SIZE : (x_tile + 1) * TILE_SIZE,
        ]
        tile = np.ascontiguousarray(tile)
    finally:
        shm.close()
    out_dir = Path(output_dir_name) / str(zoom) / str(x_tile)
    out_dir.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(tile, mode="RGBA")
    tile_format = os.getenv("DATA_TILE_FORMAT", OUTPUT_FORMAT).upper()
    if tile_format == "WEBP":
        lossless = os.getenv("DATA_TILE_WEBP_LOSSLESS", "1" if WEBP_LOSSLESS else "0") == "1"
        quality = int(os.getenv("DATA_TILE_WEBP_QUALITY", str(WEBP_QUALITY)))
        method = int(os.getenv("DATA_TILE_WEBP_METHOD", str(WEBP_METHOD)))
        image.save(
            out_dir / f"{y_tile}.webp",
            format="WEBP",
            lossless=lossless,
            quality=quality,
            method=method,
        )
    else:
        image.save(out_dir / f"{y_tile}.png", format="PNG", optimize=False, compress_level=1)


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
    futures = [executor.submit(write_tile, job) for job in jobs]
    return SharedTileBatch(shm=shm, futures=futures, tile_count=len(jobs))


def write_metadata(output_dir: Path, layers: list[LayerRef], elapsed: float, stages: dict[str, float]) -> None:
    metadata = {
        "product": "wave_sincos_height_rgba_uint8",
        "description": "RGBA data tiles: R=east propagation vector, G=north propagation vector, B=significant wave height, A=valid mask.",
        "format": OUTPUT_FORMAT.lower(),
        "formatOptions": {
            "webpLossless": WEBP_LOSSLESS if OUTPUT_FORMAT == "WEBP" else None,
            "webpQuality": WEBP_QUALITY if OUTPUT_FORMAT == "WEBP" else None,
            "webpMethod": WEBP_METHOD if OUTPUT_FORMAT == "WEBP" else None,
        },
        "tileSize": TILE_SIZE,
        "zoomLevels": list(ZOOM_LEVELS),
        "elapsedSeconds": elapsed,
        "stageTimesSeconds": stages,
        "channels": [
            {
                "channel": "R",
                "id": "wave_east",
                "min": -1,
                "max": 1,
                "decode": "east = (R / 255) * 2 - 1",
            },
            {
                "channel": "G",
                "id": "wave_north",
                "min": -1,
                "max": 1,
                "decode": "north = (G / 255) * 2 - 1",
            },
            {
                "channel": "B",
                "id": "wave_height",
                "min": WAVE_HEIGHT_MIN,
                "max": WAVE_HEIGHT_MAX,
                "decode": f"height = B / 255 * ({WAVE_HEIGHT_MAX} - {WAVE_HEIGHT_MIN}) + {WAVE_HEIGHT_MIN}",
            },
        ],
        "sourceLayers": [
            {
                "id": layer.id,
                "sourceFile": layer.grib_path.name,
                "messageNumber": layer.message_number,
                "metadata": layer.metadata,
            }
            for layer in layers
        ],
        "alpha": {"decode": "valid = alpha > 0"},
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))


def process_hour(
    hour: str, plan: ProjectionPlan | None, executor: ProcessPoolExecutor
) -> tuple[ProjectionPlan, dict[str, object]]:
    started = time.perf_counter()
    input_dir = BASE_CACHE_DIR / hour
    output_dir = OUTPUT_ROOT / hour
    output_dir.mkdir(parents=True, exist_ok=True)

    select_started = time.perf_counter()
    layers = select_wave_layers(input_dir)
    select_sec = time.perf_counter() - select_started

    load_started = time.perf_counter()
    arrays = [load_layer(layer) for layer in layers]
    load_sec = time.perf_counter() - load_started

    if plan is None:
        plan_started = time.perf_counter()
        plan = build_projection_plan(arrays[0].shape)
        plan_sec = time.perf_counter() - plan_started
    else:
        plan_sec = 0.0

    project_started = time.perf_counter()
    projected, valid = project_arrays(arrays, plan, product="wave")
    project_sec = time.perf_counter() - project_started

    pack_started = time.perf_counter()
    east, north, height = projected
    rgba = pack_sincos_rgba(east, north, height, valid)
    pack_sec = time.perf_counter() - pack_started

    tile_started = time.perf_counter()
    batches: list[SharedTileBatch] = []
    for zoom in sorted(ZOOM_LEVELS, reverse=True):
        zoom_image = rgba if zoom == MAX_ZOOM_LEVEL else resize_rgba(rgba, zoom)
        batches.append(submit_zoom_tiles(executor, zoom_image, zoom, output_dir))
    total_tiles = sum(batch.finish() for batch in batches)
    tile_sec = time.perf_counter() - tile_started

    elapsed = time.perf_counter() - started
    stages = {
        "select": select_sec,
        "load": load_sec,
        "buildProjectionPlan": plan_sec,
        "project": project_sec,
        "pack": pack_sec,
        "tileWrite": tile_sec,
    }
    write_metadata(output_dir, layers, elapsed, stages)
    return plan, {"hour": hour, "elapsed": elapsed, "tiles": total_tiles, "stageTimes": stages}


def main() -> None:
    started = time.perf_counter()
    hours = list(HOURS) if HOURS else sorted(path.name for path in BASE_CACHE_DIR.glob("f*") if path.is_dir())
    if not hours:
        raise RuntimeError(f"No cached forecast-hour directories found in {BASE_CACHE_DIR}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Input cache: {BASE_CACHE_DIR}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Hours: {', '.join(hours)}")
    print(f"Format: {OUTPUT_FORMAT} lossless={WEBP_LOSSLESS} quality={WEBP_QUALITY}")

    results: list[dict[str, object]] = []
    plan: ProjectionPlan | None = None
    with ProcessPoolExecutor(
        max_workers=TILE_WORKERS, mp_context=get_context(PROCESS_START_METHOD)
    ) as executor:
        for hour in hours:
            plan, result = process_hour(hour, plan, executor)
            results.append(result)
            stages = result["stageTimes"]
            assert isinstance(stages, dict)
            print(
                f"{hour}: elapsed={result['elapsed']:.3f}s, tiles={result['tiles']}, "
                f"load={stages['load']:.3f}s, project={stages['project']:.3f}s, "
                f"tileWrite={stages['tileWrite']:.3f}s"
            )

    elapsed = time.perf_counter() - started
    summary = {
        "elapsedSeconds": elapsed,
        "hours": hours,
        "totalTiles": sum(int(result["tiles"]) for result in results),
        "results": results,
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Total tiles: {summary['totalTiles']}")
    print(f"Total elapsed: {elapsed:.3f}s")
    print(f"Average per hour: {elapsed / len(hours):.3f}s")


if __name__ == "__main__":
    main()
