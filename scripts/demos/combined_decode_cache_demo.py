from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pygrib

from fastgrib_tiles.packing import tiles as base


BASE_CACHE_DIR = Path(os.getenv("BASE_CACHE_DIR", "s3_downloads/2026-06-02_00_00_00"))
DECODE_CACHE_DIR = Path(os.getenv("DECODE_CACHE_DIR", "decoded_layer_cache_demo"))
HOURS = tuple(hour.strip() for hour in os.getenv("FORECAST_HOURS", "").split(",") if hour.strip())
MAX_HOURS = int(os.getenv("MAX_HOURS", "1"))
DECODE_ENABLED = os.getenv("DECODE_ENABLED", "1") == "1"


@dataclass(frozen=True)
class WantedLayer:
    id: str
    selector: dict[str, str]
    product: str
    role: str


@dataclass(frozen=True)
class LayerRef:
    wanted: WantedLayer
    grib_path: Path
    message_number: int
    source_mtime_ns: int
    source_size: int
    metadata: dict[str, Any]


WANTED_LAYERS = (
    WantedLayer("wave_mwd", {"shortName": "mwd"}, "wave", "direction"),
    WantedLayer("wave_swh", {"shortName": "swh"}, "wave", "height"),
    WantedLayer("wind_10u", {"shortName": "10u"}, "wind", "east"),
    WantedLayer("wind_10v", {"shortName": "10v"}, "wind", "north"),
    WantedLayer("current_u", {"parameterName": "u-component of current"}, "current", "east"),
    WantedLayer("current_v", {"parameterName": "v-component of current"}, "current", "north"),
)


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
        "typeOfLevel",
        "level",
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
    metadata: dict[str, Any] = {}
    for key in keys:
        try:
            value = message[key]
        except Exception:
            value = getattr(message, key, None)
        if hasattr(value, "item"):
            value = value.item()
        metadata[key] = value
    return metadata


def scan_hour_once(input_dir: Path) -> dict[str, LayerRef]:
    """Open each GRIB bundle once and locate every layer needed by all products."""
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
                            wanted=wanted,
                            grib_path=grib_path,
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
        missing = ", ".join(sorted(remaining))
        raise RuntimeError(f"Missing required layer(s) in {input_dir}: {missing}")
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
        metadata.get("sourceFile") == layer.grib_path.name
        and metadata.get("messageNumber") == layer.message_number
        and metadata.get("sourceMtimeNs") == layer.source_mtime_ns
        and metadata.get("sourceSize") == layer.source_size
    )


def decode_layer(layer: LayerRef) -> np.ndarray:
    grib_file = pygrib.open(str(layer.grib_path))
    try:
        message = grib_file.message(layer.message_number)
        return base.message_to_float32(message)
    finally:
        grib_file.close()


def load_or_decode_layer(hour: str, layer: LayerRef) -> tuple[np.ndarray, str, float]:
    array_path, metadata_path = cache_paths(hour, layer.wanted.id)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if is_cache_valid(array_path, metadata_path, layer):
        return np.load(array_path, mmap_mode=None), "cache-hit", time.perf_counter() - started
    if not DECODE_ENABLED:
        raise RuntimeError(
            f"Cache miss for {hour}/{layer.wanted.id}, and DECODE_ENABLED=0. "
            "Set DECODE_ENABLED=1 to run the expensive GRIB decode path."
        )

    values = decode_layer(layer)
    np.save(array_path, values)
    metadata_path.write_text(
        json.dumps(
            {
                "id": layer.wanted.id,
                "product": layer.wanted.product,
                "role": layer.wanted.role,
                "sourceFile": layer.grib_path.name,
                "messageNumber": layer.message_number,
                "sourceMtimeNs": layer.source_mtime_ns,
                "sourceSize": layer.source_size,
                "gribMetadata": layer.metadata,
                "array": {
                    "path": array_path.name,
                    "dtype": str(values.dtype),
                    "shape": list(values.shape),
                },
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
    )
    return values, "decoded", time.perf_counter() - started


def process_hour(hour: str) -> dict[str, Any]:
    started = time.perf_counter()
    input_dir = BASE_CACHE_DIR / hour

    scan_started = time.perf_counter()
    layers = scan_hour_once(input_dir)
    scan_sec = time.perf_counter() - scan_started

    arrays: dict[str, np.ndarray] = {}
    layer_results: list[dict[str, Any]] = []
    for wanted in WANTED_LAYERS:
        values, status, elapsed = load_or_decode_layer(hour, layers[wanted.id])
        arrays[wanted.id] = values
        layer_results.append(
            {
                "id": wanted.id,
                "product": wanted.product,
                "role": wanted.role,
                "status": status,
                "elapsedSeconds": elapsed,
                "shape": list(values.shape),
                "dtype": str(values.dtype),
            }
        )

    product_inputs = {
        "wave": ["wave_mwd", "wave_swh"],
        "wind": ["wind_10u", "wind_10v"],
        "current": ["current_u", "current_v"],
    }
    products_ready = {
        product: arrays[layer_ids[0]].shape == arrays[layer_ids[1]].shape
        for product, layer_ids in product_inputs.items()
    }
    return {
        "hour": hour,
        "elapsedSeconds": time.perf_counter() - started,
        "scanSeconds": scan_sec,
        "layerResults": layer_results,
        "productsReady": products_ready,
    }


def summarize(results: list[dict[str, Any]], elapsed: float) -> dict[str, Any]:
    totals: dict[str, float] = {
        "scanSeconds": sum(float(result["scanSeconds"]) for result in results),
        "decodeOrLoadSeconds": 0.0,
        "decodedSeconds": 0.0,
        "cacheHitSeconds": 0.0,
    }
    counts = {"decoded": 0, "cache-hit": 0}
    by_layer: dict[str, dict[str, float]] = {}
    for result in results:
        for layer in result["layerResults"]:
            status = layer["status"]
            layer_elapsed = float(layer["elapsedSeconds"])
            totals["decodeOrLoadSeconds"] += layer_elapsed
            if status == "decoded":
                totals["decodedSeconds"] += layer_elapsed
                counts["decoded"] += 1
            else:
                totals["cacheHitSeconds"] += layer_elapsed
                counts["cache-hit"] += 1
            bucket = by_layer.setdefault(layer["id"], {"seconds": 0.0, "count": 0.0})
            bucket["seconds"] += layer_elapsed
            bucket["count"] += 1
    return {
        "elapsedSeconds": elapsed,
        "hours": [result["hour"] for result in results],
        "layerCount": len(WANTED_LAYERS),
        "totals": totals,
        "counts": counts,
        "averageLayerSeconds": {
            layer_id: bucket["seconds"] / bucket["count"] for layer_id, bucket in by_layer.items()
        },
        "results": results,
    }


def main() -> None:
    started = time.perf_counter()
    hours = discover_hours()
    if not hours:
        raise RuntimeError(f"No forecast-hour directories found in {BASE_CACHE_DIR}")

    print(f"Input cache: {BASE_CACHE_DIR}")
    print(f"Decoded layer cache: {DECODE_CACHE_DIR}")
    print(f"Hours: {', '.join(hours)}")
    print(f"Layers: {', '.join(layer.id for layer in WANTED_LAYERS)}")
    print(f"Decode enabled: {DECODE_ENABLED}")

    results = []
    for hour in hours:
        result = process_hour(hour)
        results.append(result)
        decoded = sum(1 for layer in result["layerResults"] if layer["status"] == "decoded")
        cache_hits = sum(1 for layer in result["layerResults"] if layer["status"] == "cache-hit")
        decode_or_load = sum(float(layer["elapsedSeconds"]) for layer in result["layerResults"])
        print(
            f"{hour}: elapsed={result['elapsedSeconds']:.3f}s, scan={result['scanSeconds']:.3f}s, "
            f"decode/load={decode_or_load:.3f}s, decoded={decoded}, cache_hits={cache_hits}",
            flush=True,
        )

    elapsed = time.perf_counter() - started
    summary = summarize(results, elapsed)
    DECODE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (DECODE_CACHE_DIR / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Total elapsed: {elapsed:.3f}s", flush=True)
    print(f"Layer decodes: {summary['counts']['decoded']}, cache hits: {summary['counts']['cache-hit']}", flush=True)
    print(f"Wrote summary: {DECODE_CACHE_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
