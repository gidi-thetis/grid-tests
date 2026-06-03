from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pygrib


BASE_CACHE_DIR = Path(os.getenv("BASE_CACHE_DIR", "s3_downloads/2026-06-02_00_00_00"))
HOUR = os.getenv("FORECAST_HOUR", "f000")
REPEATS = int(os.getenv("REPEATS", "2"))
OUTPUT_PATH = Path(os.getenv("OUTPUT_PATH", "logs/decode_method_benchmark.json"))


@dataclass(frozen=True)
class BenchmarkLayer:
    id: str
    selector: dict[str, str]
    note: str


@dataclass(frozen=True)
class LayerRef:
    layer: BenchmarkLayer
    grib_path: Path
    message_number: int
    metadata: dict[str, Any]


LAYERS = (
    BenchmarkLayer("wind_10u", {"shortName": "10u"}, "full-grid atmosphere field"),
    BenchmarkLayer("wave_mwd", {"shortName": "mwd"}, "bitmap ocean wave direction"),
    BenchmarkLayer("wave_swh", {"shortName": "swh"}, "bitmap ocean wave height"),
    BenchmarkLayer("current_u", {"parameterName": "u-component of current"}, "bitmap ocean current"),
    BenchmarkLayer("current_v", {"parameterName": "v-component of current"}, "bitmap ocean current"),
)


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


def find_layers() -> list[LayerRef]:
    input_dir = BASE_CACHE_DIR / HOUR
    remaining = {layer.id: layer for layer in LAYERS}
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
                for layer_id, layer in list(remaining.items()):
                    if selector_matches(message, layer.selector):
                        found.append(
                            LayerRef(
                                layer=layer,
                                grib_path=grib_path,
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


def open_message(layer: LayerRef) -> tuple[Any, Any]:
    grib_file = pygrib.open(str(layer.grib_path))
    return grib_file, grib_file.message(layer.message_number)


def decode_values(message: Any) -> np.ndarray:
    values = message.values
    if np.ma.isMaskedArray(values):
        values = values.filled(np.nan)
    return np.asarray(values, dtype=np.float32)


def decode_coded_values(message: Any) -> np.ndarray:
    return np.asarray(message.codedValues, dtype=np.float32)


def decode_coded_to_full_if_possible(message: Any) -> np.ndarray:
    coded = np.asarray(message.codedValues, dtype=np.float32)
    ni = int(message["Ni"])
    nj = int(message["Nj"])
    if coded.size == ni * nj:
        return coded.reshape(nj, ni)
    raise ValueError(f"codedValues has {coded.size} samples, full grid needs {ni * nj}")


def summarize_array(array: np.ndarray) -> dict[str, Any]:
    finite = np.isfinite(array)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "finite": int(finite.sum()),
        "nan": int(array.size - finite.sum()),
        "min": float(np.nanmin(array)) if finite.any() else None,
        "max": float(np.nanmax(array)) if finite.any() else None,
    }


def run_method(layer: LayerRef, name: str, func: Callable[[Any], np.ndarray]) -> dict[str, Any]:
    timings = []
    summary = None
    error = None
    for _ in range(REPEATS):
        grib_file, message = open_message(layer)
        started = time.perf_counter()
        try:
            array = func(message)
            elapsed = time.perf_counter() - started
            timings.append(elapsed)
            if summary is None:
                summary = summarize_array(array)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            timings.append(elapsed)
            error = f"{type(exc).__name__}: {exc}"
        finally:
            grib_file.close()
        if error:
            break
    return {
        "method": name,
        "timingsSeconds": timings,
        "bestSeconds": min(timings),
        "avgSeconds": sum(timings) / len(timings),
        "summary": summary,
        "error": error,
    }


def main() -> None:
    started = time.perf_counter()
    layers = find_layers()
    methods: tuple[tuple[str, Callable[[Any], np.ndarray]], ...] = (
        ("message.values full float32", decode_values),
        ("message.codedValues float32", decode_coded_values),
        ("codedValues reshape full-grid only", decode_coded_to_full_if_possible),
    )
    results = []
    print(f"Hour: {HOUR}")
    print(f"Repeats: {REPEATS}")
    for layer in layers:
        print(
            f"Layer {layer.layer.id}: {layer.grib_path.name}:{layer.message_number} "
            f"bitmap={layer.metadata.get('bitmapPresent')} values={layer.metadata.get('numberOfValues')}",
            flush=True,
        )
        method_results = []
        for name, func in methods:
            result = run_method(layer, name, func)
            method_results.append(result)
            status = result["error"] or "ok"
            print(f"  {name}: best={result['bestSeconds']:.3f}s avg={result['avgSeconds']:.3f}s {status}", flush=True)
        results.append(
            {
                "id": layer.layer.id,
                "note": layer.layer.note,
                "sourceFile": layer.grib_path.name,
                "messageNumber": layer.message_number,
                "metadata": layer.metadata,
                "methods": method_results,
            }
        )
    report = {
        "hour": HOUR,
        "repeats": REPEATS,
        "elapsedSeconds": time.perf_counter() - started,
        "results": results,
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True, default=str))
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
