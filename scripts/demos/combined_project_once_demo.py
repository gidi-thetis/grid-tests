from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pygrib

from fastgrib_tiles.packing import vector, wave


BASE_CACHE_DIR = Path(os.getenv("BASE_CACHE_DIR", "s3_downloads/2026-06-02_00_00_00"))
DECODE_CACHE_DIR = Path(os.getenv("DECODE_CACHE_DIR", "decoded_project_once_demo"))
OUTPUT_ROOT = Path(os.getenv("COMBINED_OUTPUT_ROOT", "output/combined_project_once_demo_tiles"))
HOURS = tuple(hour.strip() for hour in os.getenv("FORECAST_HOURS", "").split(",") if hour.strip())
MAX_HOURS = int(os.getenv("MAX_HOURS", "5"))
DECODE_WORKERS = max(1, int(os.getenv("DECODE_WORKERS", "6")))
TILE_WORKERS = max(1, int(os.getenv("DATA_TILE_WORKERS", str(os.cpu_count() or 8))))
PROCESS_START_METHOD = os.getenv("PROCESS_START_METHOD", "fork")


@dataclass(frozen=True)
class WantedLayer:
    id: str
    selector: dict[str, str]


@dataclass(frozen=True)
class LayerRef:
    id: str
    grib_path: str
    message_number: int
    source_mtime_ns: int
    source_size: int
    metadata: dict[str, Any]


WANTED_LAYERS = (
    WantedLayer("wave_mwd", {"shortName": "mwd"}),
    WantedLayer("wave_swh", {"shortName": "swh"}),
    WantedLayer("wind_10u", {"shortName": "10u"}),
    WantedLayer("wind_10v", {"shortName": "10v"}),
    WantedLayer("current_u", {"parameterName": "u-component of current"}),
    WantedLayer("current_v", {"parameterName": "v-component of current"}),
)
LAYER_ORDER = tuple(layer.id for layer in WANTED_LAYERS)


def discover_hours() -> list[str]:
    if HOURS:
        return list(HOURS)
    return sorted(path.name for path in BASE_CACHE_DIR.glob("f*") if path.is_dir())[:MAX_HOURS]


def selector_matches(message: object, selector: dict[str, str]) -> bool:
    return all(str(getattr(message, key, "")) == expected for key, expected in selector.items())


def message_metadata(message: object) -> dict[str, Any]:
    keys = (
        "shortName",
        "name",
        "parameterName",
        "units",
        "Ni",
        "Nj",
        "numberOfValues",
        "numberOfMissing",
        "bitmapPresent",
        "packingType",
        "bitsPerValue",
        "referenceValue",
        "binaryScaleFactor",
        "decimalScaleFactor",
    )
    out: dict[str, Any] = {}
    for key in keys:
        try:
            value = message[key]
        except Exception:
            value = getattr(message, key, None)
        if hasattr(value, "item"):
            value = value.item()
        out[key] = value
    return out


def scan_hour_once(hour: str) -> dict[str, LayerRef]:
    input_dir = BASE_CACHE_DIR / hour
    remaining = {layer.id: layer for layer in WANTED_LAYERS}
    selected: dict[str, LayerRef] = {}
    for grib_path in sorted(input_dir.glob("*.grib2")):
        if not remaining:
            break
        stat = grib_path.stat()
        grib_file = pygrib.open(str(grib_path))
        try:
            for message_number in range(1, int(grib_file.messages) + 1):
                if not remaining:
                    break
                message = grib_file.message(message_number)
                for layer_id, wanted in list(remaining.items()):
                    if selector_matches(message, wanted.selector):
                        selected[layer_id] = LayerRef(
                            id=layer_id,
                            grib_path=str(grib_path),
                            message_number=message_number,
                            source_mtime_ns=stat.st_mtime_ns,
                            source_size=stat.st_size,
                            metadata=message_metadata(message),
                        )
                        del remaining[layer_id]
                        break
        finally:
            grib_file.close()
    if remaining:
        raise RuntimeError(f"Missing required layer(s) in {input_dir}: {', '.join(sorted(remaining))}")
    return selected


def cache_paths(hour: str, layer_id: str) -> tuple[Path, Path]:
    hour_dir = DECODE_CACHE_DIR / hour
    return hour_dir / f"{layer_id}.npy", hour_dir / f"{layer_id}.json"


def is_cache_valid(array_path: Path, metadata_path: Path, layer: LayerRef) -> bool:
    if not array_path.exists() or not metadata_path.exists():
        return False
    try:
        metadata = json.loads(metadata_path.read_text())
    except json.JSONDecodeError:
        return False
    return (
        metadata.get("sourceFile") == Path(layer.grib_path).name
        and metadata.get("messageNumber") == layer.message_number
        and metadata.get("sourceMtimeNs") == layer.source_mtime_ns
        and metadata.get("sourceSize") == layer.source_size
    )


def decode_to_cache_worker(hour: str, layer: LayerRef) -> dict[str, Any]:
    array_path, metadata_path = cache_paths(hour, layer.id)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if is_cache_valid(array_path, metadata_path, layer):
        return {"id": layer.id, "status": "cache-hit", "elapsedSeconds": time.perf_counter() - started}

    grib_file = pygrib.open(layer.grib_path)
    try:
        message = grib_file.message(layer.message_number)
        values = message.values
        if np.ma.isMaskedArray(values):
            values = values.filled(np.nan)
        array = np.asarray(values, dtype=np.float32)
    finally:
        grib_file.close()

    np.save(array_path, array)
    metadata_path.write_text(
        json.dumps(
            {
                "id": layer.id,
                "sourceFile": Path(layer.grib_path).name,
                "messageNumber": layer.message_number,
                "sourceMtimeNs": layer.source_mtime_ns,
                "sourceSize": layer.source_size,
                "gribMetadata": layer.metadata,
                "array": {"path": array_path.name, "dtype": str(array.dtype), "shape": list(array.shape)},
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
    )
    return {"id": layer.id, "status": "decoded", "elapsedSeconds": time.perf_counter() - started}


def decode_hour_to_cache(hour: str, layers: dict[str, LayerRef]) -> dict[str, Any]:
    started = time.perf_counter()
    results = []
    with ProcessPoolExecutor(
        max_workers=DECODE_WORKERS, mp_context=get_context(PROCESS_START_METHOD)
    ) as executor:
        futures = [executor.submit(decode_to_cache_worker, hour, layer) for layer in layers.values()]
        for future in as_completed(futures):
            results.append(future.result())
    return {
        "elapsedSeconds": time.perf_counter() - started,
        "decoded": sum(1 for result in results if result["status"] == "decoded"),
        "cacheHits": sum(1 for result in results if result["status"] == "cache-hit"),
        "layers": sorted(results, key=lambda item: item["id"]),
    }


def load_cached_arrays(hour: str) -> tuple[dict[str, np.ndarray], float]:
    started = time.perf_counter()
    arrays = {
        layer_id: np.load(cache_paths(hour, layer_id)[0], mmap_mode=None)
        for layer_id in LAYER_ORDER
    }
    return arrays, time.perf_counter() - started


def write_product_metadata(output_dir: Path, product: str, elapsed: float, stages: dict[str, float]) -> None:
    metadata = {
        "product": product,
        "description": "Combined project-once demo output.",
        "format": wave.OUTPUT_FORMAT.lower(),
        "tileSize": wave.TILE_SIZE,
        "zoomLevels": list(wave.ZOOM_LEVELS),
        "elapsedSeconds": elapsed,
        "stageTimesSeconds": stages,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))


def write_rgba_tiles(
    rgba: np.ndarray,
    output_dir: Path,
    tile_executor: ProcessPoolExecutor,
) -> tuple[int, float]:
    started = time.perf_counter()
    batches: list[wave.SharedTileBatch] = []
    for zoom in sorted(wave.ZOOM_LEVELS, reverse=True):
        zoom_image = rgba if zoom == wave.MAX_ZOOM_LEVEL else wave.resize_rgba(rgba, zoom)
        batches.append(wave.submit_zoom_tiles(tile_executor, zoom_image, zoom, output_dir))
    total_tiles = sum(batch.finish() for batch in batches)
    return total_tiles, time.perf_counter() - started


def process_products_for_hour(
    hour: str,
    arrays: dict[str, np.ndarray],
    projection_plan: wave.ProjectionPlan | None,
    tile_executor: ProcessPoolExecutor,
) -> tuple[wave.ProjectionPlan, dict[str, Any]]:
    started = time.perf_counter()
    if projection_plan is None:
        plan_started = time.perf_counter()
        projection_plan = wave.build_projection_plan(arrays["wave_mwd"].shape)
        plan_seconds = time.perf_counter() - plan_started
    else:
        plan_seconds = 0.0

    project_started = time.perf_counter()
    projected_list, valid = wave.project_arrays([arrays[layer_id] for layer_id in LAYER_ORDER], projection_plan)
    projected = dict(zip(wave.COMBINED_LAYER_ORDER, projected_list, strict=True))
    project_seconds = time.perf_counter() - project_started

    products = {
        "wave": ("wave_east", "wave_north", "wave_swh"),
        "wind": ("wind_10u", "wind_10v"),
        "current": ("current_u", "current_v"),
    }
    product_results: dict[str, Any] = {}
    for product, layer_ids in products.items():
        product_started = time.perf_counter()
        output_dir = OUTPUT_ROOT / product / hour
        output_dir.mkdir(parents=True, exist_ok=True)

        pack_started = time.perf_counter()
        if product == "wave":
            rgba = wave.pack_sincos_rgba(
                projected[layer_ids[0]], projected[layer_ids[1]], projected[layer_ids[2]], valid
            )
        else:
            config = vector.PRODUCTS[product]
            rgba = vector.pack_vector_rgba(projected[layer_ids[0]], projected[layer_ids[1]], valid, config)
        pack_seconds = time.perf_counter() - pack_started

        total_tiles, tile_seconds = write_rgba_tiles(rgba, output_dir, tile_executor)
        elapsed = time.perf_counter() - product_started
        stages = {
            "pack": pack_seconds,
            "tileWrite": tile_seconds,
        }
        write_product_metadata(output_dir, product, elapsed, stages)
        product_results[product] = {
            "elapsedSeconds": elapsed,
            "tiles": total_tiles,
            "stageTimes": stages,
        }

    return projection_plan, {
        "elapsedSeconds": time.perf_counter() - started,
        "buildProjectionPlanSeconds": plan_seconds,
        "projectAllLayersSeconds": project_seconds,
        "products": product_results,
    }


def main() -> None:
    started = time.perf_counter()
    hours = discover_hours()
    if not hours:
        raise RuntimeError(f"No forecast-hour directories found in {BASE_CACHE_DIR}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    DECODE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Input cache: {BASE_CACHE_DIR}", flush=True)
    print(f"Decoded cache: {DECODE_CACHE_DIR}", flush=True)
    print(f"Output root: {OUTPUT_ROOT}", flush=True)
    print(f"Hours: {', '.join(hours)}", flush=True)
    print(f"Decode workers: {DECODE_WORKERS}, tile workers: {TILE_WORKERS}", flush=True)

    projection_plan: wave.ProjectionPlan | None = None
    hour_results = []
    with ProcessPoolExecutor(
        max_workers=TILE_WORKERS, mp_context=get_context(PROCESS_START_METHOD)
    ) as tile_executor:
        for hour in hours:
            hour_started = time.perf_counter()
            scan_started = time.perf_counter()
            layers = scan_hour_once(hour)
            scan_seconds = time.perf_counter() - scan_started
            decode_result = decode_hour_to_cache(hour, layers)
            arrays, load_seconds = load_cached_arrays(hour)
            projection_plan, product_result = process_products_for_hour(
                hour, arrays, projection_plan, tile_executor
            )
            elapsed = time.perf_counter() - hour_started
            hour_result = {
                "hour": hour,
                "elapsedSeconds": elapsed,
                "scanSeconds": scan_seconds,
                "decode": decode_result,
                "arrayLoadSeconds": load_seconds,
                "products": product_result,
            }
            hour_results.append(hour_result)
            product_times = product_result["products"]
            print(
                f"{hour}: total={elapsed:.3f}s scan={scan_seconds:.3f}s "
                f"decode={decode_result['elapsedSeconds']:.3f}s load={load_seconds:.3f}s "
                f"projectAll={product_result['projectAllLayersSeconds']:.3f}s "
                f"wave={product_times['wave']['elapsedSeconds']:.3f}s "
                f"wind={product_times['wind']['elapsedSeconds']:.3f}s "
                f"current={product_times['current']['elapsedSeconds']:.3f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    summary = {
        "elapsedSeconds": elapsed,
        "hours": hours,
        "decodeWorkers": DECODE_WORKERS,
        "tileWorkers": TILE_WORKERS,
        "hourResults": hour_results,
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str))
    print(f"Total elapsed: {elapsed:.3f}s", flush=True)
    print(f"Wrote summary: {OUTPUT_ROOT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
