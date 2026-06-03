from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fastgrib_tiles.packing import tiles, vector, wave

LAYER_ORDER = ("wave_mwd", "wave_swh", "wind_10u", "wind_10v", "current_u", "current_v")

RESAMPLE_LAYER_ORDER = (
    "wave_east",
    "wave_north",
    "wave_swh",
    "wind_10u",
    "wind_10v",
    "current_u",
    "current_v",
)

PRODUCT_LAYER_IDS = {
    "wave": ("wave_east", "wave_north", "wave_swh"),
    "wind": ("wind_10u", "wind_10v"),
    "current": ("current_u", "current_v"),
}


def layers_for_resample(arrays: list[np.ndarray]) -> list[np.ndarray]:
    mwd, swh, wind_u, wind_v, current_u, current_v = arrays
    east, north = wave.wave_direction_to_components(mwd)
    return [east, north, swh, wind_u, wind_v, current_u, current_v]


def project_arrays_torch(
    arrays: list[np.ndarray],
    projection_plan: wave.ProjectionPlan,
    *,
    device: torch.device | str,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    return tiles.resample_latlon_layers(
        layers_for_resample(arrays),
        projection_plan,
        device=device,
        return_tensors=True,
    )


def encode_range_torch(values: torch.Tensor, vmin: float, vmax: float) -> torch.Tensor:
    normalized = torch.clamp((values - vmin) / (vmax - vmin), 0.0, 1.0)
    encoded = torch.round(normalized * 255.0).to(torch.uint8)
    return torch.where(torch.isfinite(values), encoded, torch.zeros_like(encoded))


def encode_signed_unit_torch(values: torch.Tensor) -> torch.Tensor:
    normalized = torch.clamp((values + 1.0) * 0.5, 0.0, 1.0)
    encoded = torch.round(normalized * 255.0).to(torch.uint8)
    return torch.where(torch.isfinite(values), encoded, torch.zeros_like(encoded))


def pack_wave_torch(
    east: torch.Tensor,
    north: torch.Tensor,
    height: torch.Tensor,
    valid: torch.Tensor,
    *,
    device: torch.device | str,
) -> np.ndarray:
    dev = torch.device(device)
    rgba = torch.zeros((*east.shape, 4), device=dev, dtype=torch.uint8)
    rgba[..., 0] = encode_signed_unit_torch(east)
    rgba[..., 1] = encode_signed_unit_torch(north)
    rgba[..., 2] = encode_range_torch(height, wave.WAVE_HEIGHT_MIN, wave.WAVE_HEIGHT_MAX)
    rgba[..., 3] = (
        valid & torch.isfinite(east) & torch.isfinite(north) & torch.isfinite(height)
    ).to(torch.uint8) * 255
    return rgba.cpu().numpy()


def pack_vector_torch(
    east: torch.Tensor,
    north: torch.Tensor,
    valid: torch.Tensor,
    product: str,
    *,
    device: torch.device | str,
) -> np.ndarray:
    config = vector.PRODUCTS[product]
    speed = torch.sqrt(east * east + north * north)
    dev = torch.device(device)
    rgba = torch.zeros((*east.shape, 4), device=dev, dtype=torch.uint8)
    rgba[..., 0] = encode_range_torch(east, config.component_min, config.component_max)
    rgba[..., 1] = encode_range_torch(north, config.component_min, config.component_max)
    rgba[..., 2] = encode_range_torch(speed, config.speed_min, config.speed_max)
    rgba[..., 3] = (valid & torch.isfinite(east) & torch.isfinite(north)).to(torch.uint8) * 255
    return rgba.cpu().numpy()


def resize_rgba(image_data: np.ndarray, target_zoom: int, tile_size: int = tiles.TILE_SIZE) -> np.ndarray:
    target_size = tile_size * (2**target_zoom)
    image = Image.fromarray(np.ascontiguousarray(image_data), mode="RGBA")
    resized = image.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized)


def submit_all_zoom_tiles(
    tile_executor: ProcessPoolExecutor,
    output_root: Path,
    product: str,
    hour: str,
    rgba: np.ndarray,
    *,
    zoom_levels: tuple[int, ...],
    max_zoom_level: int,
    tile_size: int = tiles.TILE_SIZE,
) -> list[wave.SharedTileBatch]:
    output_dir = output_root / product / hour
    output_dir.mkdir(parents=True, exist_ok=True)
    batches: list[wave.SharedTileBatch] = []
    for zoom in sorted(zoom_levels, reverse=True):
        zoom_image = rgba if zoom == max_zoom_level else resize_rgba(rgba, zoom, tile_size)
        batches.append(wave.submit_zoom_tiles(tile_executor, zoom_image, zoom, output_dir))
    return batches


def write_product_metadata(
    output_dir: Path,
    product: str,
    elapsed: float,
    stages: dict[str, float],
    *,
    zoom_levels: tuple[int, ...],
    tile_size: int,
    output_format: str,
) -> None:
    metadata = {
        "product": product,
        "description": "FastGRIB native-index/imagecodecs unpack + Torch pack pipeline output.",
        "format": output_format.lower(),
        "tileSize": tile_size,
        "zoomLevels": list(zoom_levels),
        "elapsedSeconds": elapsed,
        "stageTimesSeconds": stages,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
