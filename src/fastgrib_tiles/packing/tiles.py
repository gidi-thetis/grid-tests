from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


TILE_SIZE = 256
ZOOM_LEVELS = tuple(
    sorted(int(zoom.strip()) for zoom in os.getenv("ZOOM_LEVELS", "2,3,4").split(",") if zoom.strip())
)
MAX_ZOOM_LEVEL = max(ZOOM_LEVELS)
INPUT_DIR = Path(os.getenv("GRIB_INPUT_PATH", "s3_downloads/2026-06-02_00_00_00/f000"))
OUTPUT_DIR = Path(os.getenv("DATA_TILE_OUTPUT_DIR", "output/data_tiles_wave_f000"))
OUTPUT_FORMAT = os.getenv("DATA_TILE_FORMAT", "WEBP").upper()
WEBP_LOSSLESS = os.getenv("DATA_TILE_WEBP_LOSSLESS", "1") == "1"
WEBP_METHOD = int(os.getenv("DATA_TILE_WEBP_METHOD", "0"))
WEBP_QUALITY = int(os.getenv("DATA_TILE_WEBP_QUALITY", "100"))
TILE_WORKERS = max(1, int(os.getenv("DATA_TILE_WORKERS", str(os.cpu_count() or 8))))
CHANNEL_INDEX = {"R": 0, "G": 1, "B": 2}
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

# Product defaults: R=current u, G=current v, B=significant wave height, A=valid.
# Ranges are intentionally explicit and shipped in metadata.json for client unpack.
CHANNEL_SPECS = (
    {
        "channel": "R",
        "id": "current_u",
        "selector": {"parameterName": "u-component of current"},
        "min": float(os.getenv("CURRENT_U_MIN", "-3.0")),
        "max": float(os.getenv("CURRENT_U_MAX", "3.0")),
        "units": "m/s",
    },
    {
        "channel": "G",
        "id": "current_v",
        "selector": {"parameterName": "v-component of current"},
        "min": float(os.getenv("CURRENT_V_MIN", "-3.0")),
        "max": float(os.getenv("CURRENT_V_MAX", "3.0")),
        "units": "m/s",
    },
    {
        "channel": "B",
        "id": "wave_height",
        "selector": {"shortName": "swh"},
        "min": float(os.getenv("WAVE_HEIGHT_MIN", "0.0")),
        "max": float(os.getenv("WAVE_HEIGHT_MAX", "20.0")),
        "units": "m",
    },
)


@dataclass(frozen=True)
class SelectedLayer:
    spec: dict[str, Any]
    grib_path: Path
    message_number: int
    metadata: dict[str, Any]


def message_metadata(message: Any) -> dict[str, Any]:
    keys = (
        "shortName",
        "name",
        "parameterName",
        "level",
        "typeOfLevel",
        "forecastTime",
        "validDate",
        "analDate",
        "gridType",
        "Nx",
        "Ny",
        "bitmapPresent",
        "numberOfMissing",
    )
    return {key: str(getattr(message, key, "N/A")) for key in keys}


def selector_matches(message: Any, selector: dict[str, str]) -> bool:
    for key, expected in selector.items():
        if str(getattr(message, key, "")) != expected:
            return False
    return True


def find_grib_files(input_dir: Path) -> list[Path]:
    if input_dir.is_file():
        return [input_dir]
    files = sorted(input_dir.glob("*.grib2"))
    if not files:
        raise FileNotFoundError(f"No .grib2 files found in {input_dir}")
    return files


def select_layers(input_dir: Path) -> list[SelectedLayer]:
    selected: list[SelectedLayer] = []
    remaining = list(CHANNEL_SPECS)
    for grib_path in find_grib_files(input_dir):
        import pygrib

        grib_file = pygrib.open(str(grib_path))
        try:
            for message_number in range(1, int(grib_file.messages) + 1):
                message = grib_file.message(message_number)
                for spec in list(remaining):
                    if selector_matches(message, spec["selector"]):
                        selected.append(
                            SelectedLayer(
                                spec=spec,
                                grib_path=grib_path,
                                message_number=message_number,
                                metadata=message_metadata(message),
                            )
                        )
                        remaining.remove(spec)
                        break
        finally:
            grib_file.close()
    if remaining:
        missing = ", ".join(spec["id"] for spec in remaining)
        raise RuntimeError(f"Missing required data tile layer(s): {missing}")
    return sorted(selected, key=lambda layer: CHANNEL_INDEX[layer.spec["channel"]])


def message_to_float32(message: Any) -> np.ndarray:
    values = message.values
    if np.ma.isMaskedArray(values):
        return np.asarray(values.filled(np.nan), dtype=np.float32)
    return np.asarray(values, dtype=np.float32)


def load_layer(layer: SelectedLayer) -> np.ndarray:
    import pygrib

    grib_file = pygrib.open(str(layer.grib_path))
    try:
        message = grib_file.message(layer.message_number)
        return message_to_float32(message)
    finally:
        grib_file.close()


def pack_channel(values: np.ndarray, vmin: float, vmax: float) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(values)
    clipped = np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)
    out = np.zeros(values.shape, dtype=np.uint8)
    out[valid] = np.rint(clipped[valid] * 255.0).astype(np.uint8)
    return out, valid


def latlon_to_pixel_xy(
    lat: torch.Tensor, lon: torch.Tensor, map_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    lon = ((lon + 180.0) % 360.0) - 180.0
    lat = torch.clamp(lat, -85.05112878, 85.05112878)
    sin_lat = torch.sin(torch.deg2rad(lat))
    x = ((lon + 180.0) / 360.0) * map_size
    y = (0.5 - torch.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)) * map_size
    x_idx = torch.clamp(x.floor().to(torch.int64), 0, map_size - 1)
    y_idx = torch.clamp(y.floor().to(torch.int64), 0, map_size - 1)
    return x_idx, y_idx


def pixel_xy_to_latlon(
    y: torch.Tensor, x: torch.Tensor, map_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse Web Mercator: pixel centers to lat/lon degrees."""
    lon = (x / float(map_size)) * 360.0 - 180.0
    merc_t = (0.5 - y / float(map_size)) * (4.0 * math.pi)
    exp_t = torch.exp(merc_t)
    sin_lat = (exp_t - 1.0) / (exp_t + 1.0)
    lat = torch.rad2deg(torch.asin(torch.clamp(sin_lat, -1.0, 1.0)))
    return lat, lon


@dataclass(frozen=True)
class MercatorResamplePlan:
    ny: int
    nx: int
    map_size: int
    grid: torch.Tensor


def build_mercator_resample_plan(
    shape: tuple[int, int],
    map_size: int | None = None,
    device: torch.device | None = None,
) -> MercatorResamplePlan:
    """Precompute normalized grid_sample coordinates for target-driven resampling."""
    if map_size is None:
        map_size = TILE_SIZE * (2**MAX_ZOOM_LEVEL)
    if device is None:
        device = DEVICE
    ny, nx = shape
    ys = torch.arange(map_size, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(map_size, device=device, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    lat, lon = pixel_xy_to_latlon(yy, xx, map_size)
    lon360 = (lon + 360.0) % 360.0
    lat_clamped = torch.clamp(lat, -85.05112878, 85.05112878)
    grid_x = 2.0 * lon360 / 360.0 - 1.0
    grid_y = 2.0 * (90.0 - lat_clamped) / 180.0 - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
    return MercatorResamplePlan(ny=ny, nx=nx, map_size=map_size, grid=grid)


def _pad_lon_wrap(tensor: torch.Tensor) -> torch.Tensor:
    return torch.cat((tensor, tensor[..., :1]), dim=-1)


def resample_latlon_tensors(
    tensors: list[torch.Tensor],
    plan: MercatorResamplePlan,
    *,
    mask_threshold: float = 0.5,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Bilinearly resample on-device lat/lon tensors onto a dense Web Mercator grid."""
    if not tensors:
        raise ValueError("resample_latlon_tensors requires at least one tensor")
    device = plan.grid.device
    stack = torch.stack(
        [tensor.to(device=device, dtype=torch.float32, non_blocking=True) for tensor in tensors],
        dim=0,
    )
    finite = torch.isfinite(stack)
    values = torch.where(finite, stack, torch.zeros_like(stack))
    mask = finite.float()
    values = _pad_lon_wrap(values.unsqueeze(0))
    mask = _pad_lon_wrap(mask.unsqueeze(0))
    sampled = F.grid_sample(
        values,
        plan.grid,
        mode="bilinear",
        align_corners=True,
        padding_mode="zeros",
    )[0]
    sampled_mask = F.grid_sample(
        mask,
        plan.grid,
        mode="bilinear",
        align_corners=True,
        padding_mode="zeros",
    )[0]
    # On MPS, .max(dim=0).values is ~170x slower than .amax(dim=0)
    # because it also computes argmax via a slow indices path.
    valid = sampled_mask.amax(dim=0) > mask_threshold
    projected = [torch.where(valid, layer, torch.nan) for layer in sampled]
    return projected, valid


def resample_latlon_layers(
    arrays: list[np.ndarray],
    plan: MercatorResamplePlan,
    *,
    device: torch.device | None = None,
    return_tensors: bool = False,
    mask_threshold: float = 0.5,
) -> tuple[list[np.ndarray] | list[torch.Tensor], np.ndarray | torch.Tensor]:
    """Bilinearly resample regular lat/lon layers onto a dense Web Mercator grid."""
    target_device = device or plan.grid.device
    tensors = [
        torch.from_numpy(array.astype(np.float32, copy=False)).to(device=target_device)
        for array in arrays
    ]
    projected, valid = resample_latlon_tensors(tensors, plan, mask_threshold=mask_threshold)
    if return_tensors:
        return projected, valid
    return (
        [layer.detach().cpu().numpy() for layer in projected],
        valid.detach().cpu().numpy(),
    )


def project_regular_latlon_layers(
    arrays: list[np.ndarray], shape: tuple[int, int], target_zoom: int
) -> tuple[list[np.ndarray], np.ndarray]:
    """Project regular_ll source arrays into a Web Mercator global grid."""
    map_size = TILE_SIZE * (2**target_zoom)
    plan = build_mercator_resample_plan(shape, map_size=map_size)
    return resample_latlon_layers(arrays, plan)


def resize_rgba_nearest(image_data: np.ndarray, target_zoom: int) -> np.ndarray:
    target_size = TILE_SIZE * (2**target_zoom)
    image = Image.fromarray(np.ascontiguousarray(image_data), mode="RGBA")
    resized = image.resize((target_size, target_size), resample=Image.Resampling.NEAREST)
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
    output_dir = Path(output_dir_name)
    out_dir = output_dir / str(zoom) / str(x_tile)
    out_dir.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(tile, mode="RGBA")
    if OUTPUT_FORMAT == "WEBP":
        image.save(
            out_dir / f"{y_tile}.webp",
            format="WEBP",
            lossless=WEBP_LOSSLESS,
            quality=WEBP_QUALITY,
            method=WEBP_METHOD,
        )
    else:
        image.save(out_dir / f"{y_tile}.png", format="PNG", optimize=False, compress_level=1)


def write_zoom_tiles(image_data: np.ndarray, zoom: int, output_dir: Path) -> int:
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
    try:
        with ProcessPoolExecutor(max_workers=TILE_WORKERS) as executor:
            list(executor.map(write_tile, jobs))
        return len(jobs)
    finally:
        shm.close()
        shm.unlink()


def write_metadata(
    output_dir: Path,
    selected_layers: list[SelectedLayer],
    source_shape: tuple[int, int],
    tile_counts: dict[int, int],
    elapsed: float,
) -> None:
    metadata = {
        "product": "wave_current_height_rgba_uint8",
        "description": "RGBA data tiles: R=current u, G=current v, B=significant wave height, A=valid mask.",
        "format": OUTPUT_FORMAT.lower(),
        "formatOptions": {
            "webpLossless": WEBP_LOSSLESS if OUTPUT_FORMAT == "WEBP" else None,
            "webpMethod": WEBP_METHOD if OUTPUT_FORMAT == "WEBP" else None,
        },
        "tileSize": TILE_SIZE,
        "zoomLevels": list(ZOOM_LEVELS),
        "sourceShape": {"height": source_shape[0], "width": source_shape[1]},
        "tileCounts": {str(zoom): count for zoom, count in tile_counts.items()},
        "elapsedSeconds": elapsed,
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
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))


def main() -> None:
    started = time.perf_counter()
    input_dir = INPUT_DIR
    output_dir = OUTPUT_DIR
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Zooms: {ZOOM_LEVELS}")
    print(f"Format: {OUTPUT_FORMAT} lossless={WEBP_LOSSLESS if OUTPUT_FORMAT == 'WEBP' else 'n/a'}")

    selected_layers = select_layers(input_dir)
    print("Selected layers:")
    for layer in selected_layers:
        print(
            f"  {layer.spec['channel']} {layer.spec['id']}: "
            f"{layer.grib_path.name}#{layer.message_number} "
            f"{layer.metadata['shortName']} {layer.metadata['name']}"
        )

    load_started = time.perf_counter()
    arrays = [load_layer(layer) for layer in selected_layers]
    print(f"Loaded {len(arrays)} arrays in {time.perf_counter() - load_started:.3f}s")
    shape = arrays[0].shape
    if any(array.shape != shape for array in arrays):
        raise RuntimeError(f"Selected arrays have different shapes: {[array.shape for array in arrays]}")

    project_started = time.perf_counter()
    projected_arrays, projected_valid = project_regular_latlon_layers(
        arrays, shape, MAX_ZOOM_LEVEL
    )
    print(
        f"Projected arrays to z{MAX_ZOOM_LEVEL} grid "
        f"{projected_arrays[0].shape} in {time.perf_counter() - project_started:.3f}s"
    )

    pack_started = time.perf_counter()
    projected_shape = projected_arrays[0].shape
    rgba = np.zeros((projected_shape[0], projected_shape[1], 4), dtype=np.uint8)
    valid_mask = projected_valid.copy()
    for layer, values in zip(selected_layers, projected_arrays, strict=True):
        packed, valid = pack_channel(values, layer.spec["min"], layer.spec["max"])
        channel_index = CHANNEL_INDEX[layer.spec["channel"]]
        rgba[..., channel_index] = packed
        valid_mask &= valid
    rgba[..., 3] = valid_mask.astype(np.uint8) * 255
    print(f"Packed RGBA in {time.perf_counter() - pack_started:.3f}s")

    tile_counts: dict[int, int] = {}
    for zoom in sorted(ZOOM_LEVELS, reverse=True):
        zoom_started = time.perf_counter()
        if zoom == MAX_ZOOM_LEVEL:
            zoom_image = rgba
        else:
            zoom_image = resize_rgba_nearest(rgba, zoom)
        tile_counts[zoom] = write_zoom_tiles(zoom_image, zoom, output_dir)
        print(
            f"Zoom {zoom}: wrote {tile_counts[zoom]} tiles "
            f"in {time.perf_counter() - zoom_started:.3f}s"
        )

    elapsed = time.perf_counter() - started
    write_metadata(output_dir, selected_layers, projected_shape, tile_counts, elapsed)
    print(f"Total tiles: {sum(tile_counts.values())}")
    print(f"Elapsed: {elapsed:.3f}s")


if __name__ == "__main__":
    main()
