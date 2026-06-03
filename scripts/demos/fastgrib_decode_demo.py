from __future__ import annotations

import json
import mmap
import os
import time
from pathlib import Path
from typing import Any

import imagecodecs
import numpy as np
import pygrib
import torch

import fastgrib_native
from fastgrib_tiles.packing import wave


BASE_CACHE_DIR = Path(os.getenv("BASE_CACHE_DIR", "s3_downloads/2026-06-02_00_00_00"))
HOUR = os.getenv("FORECAST_HOUR", "f000")
OUTPUT_PATH = Path(os.getenv("OUTPUT_PATH", "logs/fastgrib_decode_demo.json"))
VALIDATE = os.getenv("VALIDATE", "1") == "1"
DEVICE = wave.DEVICE


def native_scan_hour(hour: str) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for grib_path in sorted((BASE_CACHE_DIR / hour).glob("*.grib2")):
        for row in fastgrib_native.index_file(str(grib_path), True):
            layer_id = row["targetId"]
            if layer_id and layer_id not in selected:
                selected[layer_id] = dict(row)
    return selected


def decode_codestream(row: dict[str, Any]) -> np.ndarray:
    path = Path(row["sourceFile"])
    offset = int(row["section7PayloadOffset"])
    length = int(row["section7PayloadLength"])
    with path.open("rb") as file_obj:
        with mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            payload = memoryview(mapped)[offset : offset + length]
            try:
                return imagecodecs.jpeg2k_decode(payload)
            finally:
                payload.release()


def scale_and_expand(row: dict[str, Any], decoded: np.ndarray) -> np.ndarray:
    raw = torch.from_numpy(np.asarray(decoded).reshape(-1)).to(device=DEVICE, dtype=torch.float32)
    binary_scale = float(2.0 ** int(row["binaryScaleFactor"]))
    decimal_scale = float(10.0 ** int(row["decimalScaleFactor"]))
    values = (float(row["referenceValue"]) + raw * binary_scale) / decimal_scale

    ni = int(row["Ni"])
    nj = int(row["Nj"])
    full_count = ni * nj
    if not row["bitmapPresent"]:
        return values.reshape(nj, ni).cpu().numpy().astype(np.float32, copy=False)

    indices_np = fastgrib_native.bitmap_indices(
        row["sourceFile"],
        int(row["section6Offset"]),
        int(row["section6Length"]),
        full_count,
    )
    indices = torch.from_numpy(np.asarray(indices_np)).to(device=DEVICE, dtype=torch.int64)
    full = torch.full((full_count,), float("nan"), device=DEVICE, dtype=torch.float32)
    full[indices] = values
    return full.reshape(nj, ni).cpu().numpy()


def fast_decode_layer(row: dict[str, Any]) -> tuple[np.ndarray, dict[str, float]]:
    decode_started = time.perf_counter()
    decoded = decode_codestream(row)
    decode_seconds = time.perf_counter() - decode_started

    scale_started = time.perf_counter()
    values = scale_and_expand(row, decoded)
    scale_seconds = time.perf_counter() - scale_started
    return values, {"jpeg2000Decode": decode_seconds, "scaleExpand": scale_seconds}


def pygrib_reference(row: dict[str, Any]) -> np.ndarray:
    grib_file = pygrib.open(row["sourceFile"])
    try:
        message = grib_file.message(int(row["messageIndex"]))
        values = message.values
        if np.ma.isMaskedArray(values):
            values = values.filled(np.nan)
        return np.asarray(values, dtype=np.float32)
    finally:
        grib_file.close()


def summarize(values: np.ndarray) -> dict[str, Any]:
    finite = np.isfinite(values)
    return {
        "shape": list(values.shape),
        "dtype": str(values.dtype),
        "finite": int(finite.sum()),
        "nan": int(values.size - finite.sum()),
        "min": float(np.nanmin(values)) if finite.any() else None,
        "max": float(np.nanmax(values)) if finite.any() else None,
    }


def validate(row: dict[str, Any], fast_values: np.ndarray) -> dict[str, Any]:
    started = time.perf_counter()
    reference = pygrib_reference(row)
    valid = np.isfinite(reference) & np.isfinite(fast_values)
    diff = np.abs(reference[valid] - fast_values[valid])
    return {
        "elapsedSeconds": time.perf_counter() - started,
        "shapeMatches": reference.shape == fast_values.shape,
        "finiteCountMatches": int(np.isfinite(reference).sum()) == int(np.isfinite(fast_values).sum()),
        "maxAbsError": float(diff.max()) if diff.size else None,
        "meanAbsError": float(diff.mean()) if diff.size else None,
    }


def main() -> None:
    started = time.perf_counter()
    layers = native_scan_hour(HOUR)
    ordered_ids = ["wave_mwd", "wave_swh", "wind_10u", "wind_10v", "current_u", "current_v"]
    results = []
    print(f"Hour: {HOUR}")
    print(f"Device: {DEVICE}")
    print(f"Validate: {VALIDATE}")
    for layer_id in ordered_ids:
        row = layers[layer_id]
        layer_started = time.perf_counter()
        values, timings = fast_decode_layer(row)
        result = {
            "id": layer_id,
            "elapsedSeconds": time.perf_counter() - layer_started,
            "timings": timings,
            "summary": summarize(values),
            "metadata": {
                "sourceFile": Path(row["sourceFile"]).name,
                "messageIndex": row["messageIndex"],
                "bitmapPresent": row["bitmapPresent"],
                "numberOfValues": row["numberOfValues"],
                "referenceValue": row["referenceValue"],
                "binaryScaleFactor": row["binaryScaleFactor"],
                "decimalScaleFactor": row["decimalScaleFactor"],
                "bitsPerValue": row["bitsPerValue"],
            },
        }
        if VALIDATE:
            result["validation"] = validate(row, values)
        results.append(result)
        validation = result.get("validation", {})
        err = validation.get("maxAbsError", "n/a")
        print(
            f"{layer_id}: total={result['elapsedSeconds']:.3f}s "
            f"j2k={timings['jpeg2000Decode']:.3f}s scale={timings['scaleExpand']:.3f}s "
            f"max_err={err}",
            flush=True,
        )
    report = {
        "hour": HOUR,
        "device": str(DEVICE),
        "validate": VALIDATE,
        "elapsedSeconds": time.perf_counter() - started,
        "results": results,
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True, default=str))
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
