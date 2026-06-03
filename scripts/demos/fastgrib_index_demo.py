from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pygrib

import fastgrib_native


BASE_CACHE_DIR = Path(os.getenv("BASE_CACHE_DIR", "s3_downloads/2026-06-02_00_00_00"))
HOURS = tuple(hour.strip() for hour in os.getenv("FORECAST_HOURS", "").split(",") if hour.strip())
MAX_HOURS = int(os.getenv("MAX_HOURS", "5"))
OUTPUT_PATH = Path(os.getenv("OUTPUT_PATH", "logs/fastgrib_index_demo.json"))

TARGET_KEYS = {
    (10, 0, 14, None): "wave_mwd",
    (10, 0, 3, None): "wave_swh",
    (0, 2, 2, 10): "wind_10u",
    (0, 2, 3, 10): "wind_10v",
    (10, 1, 2, None): "current_u",
    (10, 1, 3, None): "current_v",
}


def discover_hours() -> list[str]:
    if HOURS:
        return list(HOURS)
    return sorted(path.name for path in BASE_CACHE_DIR.glob("f*") if path.is_dir())[:MAX_HOURS]


def target_id_from_message(message: Any) -> str:
    discipline = int(message["discipline"])
    category = int(message["parameterCategory"])
    number = int(message["parameterNumber"])
    level = int(message["level"]) if str(message["typeOfLevel"]) == "heightAboveGround" else None
    return TARGET_KEYS.get((discipline, category, number, level)) or TARGET_KEYS.get(
        (discipline, category, number, None), ""
    )


def pygrib_scan_hour(hour: str) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for grib_path in sorted((BASE_CACHE_DIR / hour).glob("*.grib2")):
        grib_file = pygrib.open(str(grib_path))
        try:
            for message_number in range(1, int(grib_file.messages) + 1):
                message = grib_file.message(message_number)
                layer_id = target_id_from_message(message)
                if layer_id and layer_id not in selected:
                    selected[layer_id] = {
                        "sourceFile": grib_path.name,
                        "messageNumber": message_number,
                        "bitmapPresent": int(message["bitmapPresent"]),
                        "numberOfValues": int(message["numberOfValues"]),
                        "Ni": int(message["Ni"]),
                        "Nj": int(message["Nj"]),
                    }
        finally:
            grib_file.close()
    return selected


def native_scan_hour(hour: str) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for grib_path in sorted((BASE_CACHE_DIR / hour).glob("*.grib2")):
        for row in fastgrib_native.index_file(str(grib_path), True):
            layer_id = row["targetId"]
            if layer_id and layer_id not in selected:
                selected[layer_id] = dict(row)
    return selected


def validate_bitmaps(native_layers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    validations: dict[str, Any] = {}
    for layer_id, row in native_layers.items():
        if not row["bitmapPresent"]:
            continue
        full_grid_cells = int(row["Ni"]) * int(row["Nj"])
        indices = fastgrib_native.bitmap_indices(
            row["sourceFile"],
            int(row["section6Offset"]),
            int(row["section6Length"]),
            full_grid_cells,
        )
        validations[layer_id] = {
            "validIndexCount": int(indices.shape[0]),
            "numberOfValues": int(row["numberOfValues"]),
            "matches": int(indices.shape[0]) == int(row["numberOfValues"]),
        }
    return validations


def main() -> None:
    hours = discover_hours()
    results = []
    for hour in hours:
        py_started = time.perf_counter()
        py_layers = pygrib_scan_hour(hour)
        py_seconds = time.perf_counter() - py_started

        native_started = time.perf_counter()
        native_layers = native_scan_hour(hour)
        native_seconds = time.perf_counter() - native_started

        bitmap_started = time.perf_counter()
        bitmap_validations = validate_bitmaps(native_layers)
        bitmap_seconds = time.perf_counter() - bitmap_started

        same_ids = sorted(py_layers) == sorted(native_layers)
        print(
            f"{hour}: pygrib_scan={py_seconds:.4f}s native_scan={native_seconds:.4f}s "
            f"bitmap_indices={bitmap_seconds:.4f}s ids_match={same_ids}",
            flush=True,
        )
        results.append(
            {
                "hour": hour,
                "pygribScanSeconds": py_seconds,
                "nativeScanSeconds": native_seconds,
                "bitmapIndexSeconds": bitmap_seconds,
                "idsMatch": same_ids,
                "pygribLayers": py_layers,
                "nativeLayers": native_layers,
                "bitmapValidations": bitmap_validations,
            }
        )

    report = {
        "hours": hours,
        "results": results,
        "totals": {
            "pygribScanSeconds": sum(item["pygribScanSeconds"] for item in results),
            "nativeScanSeconds": sum(item["nativeScanSeconds"] for item in results),
            "bitmapIndexSeconds": sum(item["bitmapIndexSeconds"] for item in results),
        },
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True, default=str))
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
