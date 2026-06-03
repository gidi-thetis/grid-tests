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


BASE_CACHE_DIR = Path(os.getenv("BASE_CACHE_DIR", "s3_downloads/2026-06-02_00_00_00"))
HOUR = os.getenv("FORECAST_HOUR", "f000")
WORKERS = tuple(
    int(value.strip())
    for value in os.getenv("WORKERS", "1,2,3,4,6").split(",")
    if value.strip()
)
PROCESS_START_METHOD = os.getenv("PROCESS_START_METHOD", "fork")
OUTPUT_PATH = Path(os.getenv("OUTPUT_PATH", "logs/parallel_decode_benchmark.json"))


@dataclass(frozen=True)
class WantedLayer:
    id: str
    selector: dict[str, str]


@dataclass(frozen=True)
class LayerRef:
    id: str
    grib_path: str
    message_number: int
    metadata: dict[str, Any]


WANTED_LAYERS = (
    WantedLayer("wave_mwd", {"shortName": "mwd"}),
    WantedLayer("wave_swh", {"shortName": "swh"}),
    WantedLayer("wind_10u", {"shortName": "10u"}),
    WantedLayer("wind_10v", {"shortName": "10v"}),
    WantedLayer("current_u", {"parameterName": "u-component of current"}),
    WantedLayer("current_v", {"parameterName": "v-component of current"}),
)


def selector_matches(message: object, selector: dict[str, str]) -> bool:
    return all(str(getattr(message, key, "")) == expected for key, expected in selector.items())


def message_metadata(message: object) -> dict[str, Any]:
    keys = (
        "shortName",
        "name",
        "parameterName",
        "Ni",
        "Nj",
        "numberOfValues",
        "numberOfMissing",
        "bitmapPresent",
        "packingType",
        "bitsPerValue",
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


def find_layers() -> list[LayerRef]:
    input_dir = BASE_CACHE_DIR / HOUR
    remaining = {layer.id: layer for layer in WANTED_LAYERS}
    found: list[LayerRef] = []
    for grib_path in sorted(input_dir.glob("*.grib2")):
        if not remaining:
            break
        grib_file = pygrib.open(str(grib_path))
        try:
            for message_number in range(1, int(grib_file.messages) + 1):
                if not remaining:
                    break
                message = grib_file.message(message_number)
                for layer_id, wanted in list(remaining.items()):
                    if selector_matches(message, wanted.selector):
                        found.append(
                            LayerRef(
                                id=layer_id,
                                grib_path=str(grib_path),
                                message_number=message_number,
                                metadata=message_metadata(message),
                            )
                        )
                        del remaining[layer_id]
                        break
        finally:
            grib_file.close()
    if remaining:
        raise RuntimeError(f"Missing layer(s): {', '.join(sorted(remaining))}")
    return found


def decode_worker(layer: LayerRef) -> dict[str, Any]:
    started = time.perf_counter()
    grib_file = pygrib.open(layer.grib_path)
    try:
        message = grib_file.message(layer.message_number)
        values = message.values
        if np.ma.isMaskedArray(values):
            values = values.filled(np.nan)
        array = np.asarray(values, dtype=np.float32)
        finite = np.isfinite(array)
        return {
            "id": layer.id,
            "elapsedSeconds": time.perf_counter() - started,
            "shape": list(array.shape),
            "finite": int(finite.sum()),
            "nan": int(array.size - finite.sum()),
        }
    finally:
        grib_file.close()


def run_sequential(layers: list[LayerRef]) -> dict[str, Any]:
    started = time.perf_counter()
    results = [decode_worker(layer) for layer in layers]
    return {
        "workers": 1,
        "mode": "sequential",
        "elapsedSeconds": time.perf_counter() - started,
        "layerResults": results,
    }


def run_parallel(layers: list[LayerRef], workers: int) -> dict[str, Any]:
    started = time.perf_counter()
    results = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context(PROCESS_START_METHOD)
    ) as executor:
        futures = [executor.submit(decode_worker, layer) for layer in layers]
        for future in as_completed(futures):
            results.append(future.result())
    return {
        "workers": workers,
        "mode": "parallel",
        "elapsedSeconds": time.perf_counter() - started,
        "layerResults": sorted(results, key=lambda item: item["id"]),
    }


def main() -> None:
    layers = find_layers()
    print(f"Hour: {HOUR}")
    print(f"Process start method: {PROCESS_START_METHOD}")
    print("Layers: " + ", ".join(layer.id for layer in layers))

    runs = []
    for workers in WORKERS:
        if workers == 1:
            result = run_sequential(layers)
        else:
            result = run_parallel(layers, workers)
        runs.append(result)
        print(
            f"workers={workers}: elapsed={result['elapsedSeconds']:.3f}s "
            f"sum_layer_time={sum(layer['elapsedSeconds'] for layer in result['layerResults']):.3f}s",
            flush=True,
        )

    report = {
        "hour": HOUR,
        "workers": list(WORKERS),
        "processStartMethod": PROCESS_START_METHOD,
        "layers": [layer.__dict__ for layer in layers],
        "runs": runs,
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True, default=str))
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
