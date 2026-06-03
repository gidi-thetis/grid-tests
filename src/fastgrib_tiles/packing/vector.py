from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from fastgrib_tiles.packing import tiles as base
from fastgrib_tiles.packing import wave as core


BASE_CACHE_DIR = Path(os.getenv("BASE_CACHE_DIR", "s3_downloads/2026-06-02_00_00_00"))
PRODUCT = os.getenv("VECTOR_PRODUCT", "wind").lower()
HOURS = tuple(hour.strip() for hour in os.getenv("FORECAST_HOURS", "").split(",") if hour.strip())
OUTPUT_ROOT = Path(
    os.getenv("DATA_FORECAST_OUTPUT_DIR", f"output/data_tiles_{PRODUCT}_vector_q70")
)
TILE_WORKERS = core.TILE_WORKERS
PROCESS_START_METHOD = core.PROCESS_START_METHOD
ZOOM_LEVELS = core.ZOOM_LEVELS
MAX_ZOOM_LEVEL = core.MAX_ZOOM_LEVEL


@dataclass(frozen=True)
class ProductConfig:
    product: str
    output_description: str
    east_selector: dict[str, str]
    north_selector: dict[str, str]
    units: str
    component_min: float
    component_max: float
    speed_min: float
    speed_max: float


PRODUCTS = {
    "wind": ProductConfig(
        product="wind",
        output_description="10m wind vector tiles.",
        east_selector={"shortName": "10u"},
        north_selector={"shortName": "10v"},
        units="m s**-1",
        component_min=float(os.getenv("WIND_COMPONENT_MIN", "-50.0")),
        component_max=float(os.getenv("WIND_COMPONENT_MAX", "50.0")),
        speed_min=0.0,
        speed_max=float(os.getenv("WIND_SPEED_MAX", "60.0")),
    ),
    "current": ProductConfig(
        product="current",
        output_description="Surface ocean current vector tiles.",
        east_selector={"parameterName": "u-component of current"},
        north_selector={"parameterName": "v-component of current"},
        units="m s**-1",
        component_min=float(os.getenv("CURRENT_COMPONENT_MIN", "-3.0")),
        component_max=float(os.getenv("CURRENT_COMPONENT_MAX", "3.0")),
        speed_min=0.0,
        speed_max=float(os.getenv("CURRENT_SPEED_MAX", "3.0")),
    ),
}


def active_config() -> ProductConfig:
    try:
        return PRODUCTS[PRODUCT]
    except KeyError as exc:
        raise RuntimeError(f"Unknown VECTOR_PRODUCT={PRODUCT!r}. Use one of: {', '.join(PRODUCTS)}") from exc


def select_vector_layers(input_dir: Path, config: ProductConfig) -> list[core.LayerRef]:
    specs = [
        (f"{config.product}_east", config.east_selector),
        (f"{config.product}_north", config.north_selector),
    ]
    selected: list[core.LayerRef] = []
    remaining = list(specs)
    import pygrib

    for grib_path in sorted(input_dir.glob("*.grib2")):
        grib_file = pygrib.open(str(grib_path))
        try:
            for message_number in range(1, int(grib_file.messages) + 1):
                message = grib_file.message(message_number)
                for spec in list(remaining):
                    layer_id, selector = spec
                    if core.selector_matches(message, selector):
                        selected.append(
                            core.LayerRef(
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


def encode_range(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    clipped = np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)
    out = np.zeros(values.shape, dtype=np.uint8)
    valid = np.isfinite(values)
    out[valid] = np.rint(clipped[valid] * 255.0).astype(np.uint8)
    return out


def pack_vector_rgba(east: np.ndarray, north: np.ndarray, valid_mask: np.ndarray, config: ProductConfig) -> np.ndarray:
    speed = np.hypot(east, north)
    valid = valid_mask & np.isfinite(east) & np.isfinite(north)
    rgba = np.zeros((*east.shape, 4), dtype=np.uint8)
    rgba[..., 0] = encode_range(east, config.component_min, config.component_max)
    rgba[..., 1] = encode_range(north, config.component_min, config.component_max)
    rgba[..., 2] = encode_range(speed, config.speed_min, config.speed_max)
    rgba[..., 3] = valid.astype(np.uint8) * 255
    return rgba


def write_metadata(
    output_dir: Path,
    layers: list[core.LayerRef],
    elapsed: float,
    stages: dict[str, float],
    config: ProductConfig,
) -> None:
    metadata = {
        "product": f"{config.product}_vector_speed_rgba_uint8",
        "description": f"RGBA data tiles: R=east component, G=north component, B=speed, A=valid mask. {config.output_description}",
        "format": core.OUTPUT_FORMAT.lower(),
        "formatOptions": {
            "webpLossless": core.WEBP_LOSSLESS if core.OUTPUT_FORMAT == "WEBP" else None,
            "webpQuality": core.WEBP_QUALITY if core.OUTPUT_FORMAT == "WEBP" else None,
            "webpMethod": core.WEBP_METHOD if core.OUTPUT_FORMAT == "WEBP" else None,
        },
        "tileSize": core.TILE_SIZE,
        "zoomLevels": list(ZOOM_LEVELS),
        "elapsedSeconds": elapsed,
        "stageTimesSeconds": stages,
        "channels": [
            {
                "channel": "R",
                "id": f"{config.product}_east",
                "min": config.component_min,
                "max": config.component_max,
                "units": config.units,
            },
            {
                "channel": "G",
                "id": f"{config.product}_north",
                "min": config.component_min,
                "max": config.component_max,
                "units": config.units,
            },
            {
                "channel": "B",
                "id": f"{config.product}_speed",
                "min": config.speed_min,
                "max": config.speed_max,
                "units": config.units,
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
    hour: str,
    plan: core.ProjectionPlan | None,
    executor: ProcessPoolExecutor,
    config: ProductConfig,
) -> tuple[core.ProjectionPlan, dict[str, object]]:
    started = time.perf_counter()
    input_dir = BASE_CACHE_DIR / hour
    output_dir = OUTPUT_ROOT / hour
    output_dir.mkdir(parents=True, exist_ok=True)

    select_started = time.perf_counter()
    layers = select_vector_layers(input_dir, config)
    select_sec = time.perf_counter() - select_started

    load_started = time.perf_counter()
    arrays = [core.load_layer(layer) for layer in layers]
    load_sec = time.perf_counter() - load_started

    if plan is None:
        plan_started = time.perf_counter()
        plan = core.build_projection_plan(arrays[0].shape)
        plan_sec = time.perf_counter() - plan_started
    else:
        plan_sec = 0.0

    project_started = time.perf_counter()
    projected, valid = core.project_arrays(arrays, plan, product="vector")
    project_sec = time.perf_counter() - project_started

    pack_started = time.perf_counter()
    rgba = pack_vector_rgba(projected[0], projected[1], valid, config)
    pack_sec = time.perf_counter() - pack_started

    tile_started = time.perf_counter()
    batches: list[core.SharedTileBatch] = []
    for zoom in sorted(ZOOM_LEVELS, reverse=True):
        zoom_image = rgba if zoom == MAX_ZOOM_LEVEL else core.resize_rgba(rgba, zoom)
        batches.append(core.submit_zoom_tiles(executor, zoom_image, zoom, output_dir))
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
    write_metadata(output_dir, layers, elapsed, stages, config)
    return plan, {"hour": hour, "elapsed": elapsed, "tiles": total_tiles, "stageTimes": stages}


def main() -> None:
    started = time.perf_counter()
    config = active_config()
    hours = list(HOURS) if HOURS else sorted(path.name for path in BASE_CACHE_DIR.glob("f*") if path.is_dir())
    if not hours:
        raise RuntimeError(f"No cached forecast-hour directories found in {BASE_CACHE_DIR}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Product: {config.product}")
    print(f"Input cache: {BASE_CACHE_DIR}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Hours: {', '.join(hours)}")
    print(f"Format: {core.OUTPUT_FORMAT} lossless={core.WEBP_LOSSLESS} quality={core.WEBP_QUALITY}")

    results: list[dict[str, object]] = []
    plan: core.ProjectionPlan | None = None
    with ProcessPoolExecutor(
        max_workers=TILE_WORKERS, mp_context=get_context(PROCESS_START_METHOD)
    ) as executor:
        for hour in hours:
            plan, result = process_hour(hour, plan, executor, config)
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
        "product": config.product,
        "totalTiles": sum(int(result["tiles"]) for result in results),
        "results": results,
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Total tiles: {summary['totalTiles']}")
    print(f"Total elapsed: {elapsed:.3f}s")
    print(f"Average per hour: {elapsed / len(hours):.3f}s")


if __name__ == "__main__":
    main()
