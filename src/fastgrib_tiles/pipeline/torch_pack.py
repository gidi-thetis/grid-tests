from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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


def wave_direction_to_components_torch(direction_deg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    theta = torch.deg2rad(direction_deg + 180.0)
    return torch.sin(theta), torch.cos(theta)


def layers_for_resample_tensors(tensors_by_id: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    east, north = wave_direction_to_components_torch(tensors_by_id["wave_mwd"])
    return [
        east,
        north,
        tensors_by_id["wave_swh"],
        tensors_by_id["wind_10u"],
        tensors_by_id["wind_10v"],
        tensors_by_id["current_u"],
        tensors_by_id["current_v"],
    ]


def layers_for_resample(arrays: list[np.ndarray]) -> list[np.ndarray]:
    mwd, swh, wind_u, wind_v, current_u, current_v = arrays
    east, north = wave.wave_direction_to_components(mwd)
    return [east, north, swh, wind_u, wind_v, current_u, current_v]


def project_tensors_torch(
    tensors_by_id: dict[str, torch.Tensor],
    projection_plan: wave.ProjectionPlan,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Project on-device source tensors onto the Mercator grid."""
    resample_inputs = layers_for_resample_tensors(tensors_by_id)
    projected_list, valid = tiles.resample_latlon_tensors(resample_inputs, projection_plan)
    return dict(zip(RESAMPLE_LAYER_ORDER, projected_list, strict=True)), valid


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


def _downsample_float(tensor: torch.Tensor, target_size: int) -> torch.Tensor:
    """Box-filter downscale of a 2-D float tensor to (target_size, target_size).

    NaN-aware: NaNs are zeroed for the filter and re-applied via the validity mask.
    """
    if tensor.shape[-1] == target_size and tensor.shape[-2] == target_size:
        return tensor
    finite = torch.isfinite(tensor)
    values = torch.where(finite, tensor, torch.zeros_like(tensor))
    weights = finite.to(tensor.dtype)
    values4 = values.unsqueeze(0).unsqueeze(0)
    weights4 = weights.unsqueeze(0).unsqueeze(0)
    resized_values = F.interpolate(values4, size=(target_size, target_size), mode="area")[0, 0]
    resized_weights = F.interpolate(weights4, size=(target_size, target_size), mode="area")[0, 0]
    valid = resized_weights > 0
    out = torch.where(valid, resized_values / resized_weights.clamp_min(1e-6), torch.full_like(resized_values, float("nan")))
    return out


def _downsample_bool(mask: torch.Tensor, target_size: int) -> torch.Tensor:
    if mask.shape[-1] == target_size and mask.shape[-2] == target_size:
        return mask
    m = mask.to(torch.float32).unsqueeze(0).unsqueeze(0)
    resized = F.interpolate(m, size=(target_size, target_size), mode="area")[0, 0]
    return resized > 0.5


def pack_wave_rgba_tensor(
    east: torch.Tensor,
    north: torch.Tensor,
    height: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    rgba = torch.zeros((*east.shape, 4), device=east.device, dtype=torch.uint8)
    rgba[..., 0] = encode_signed_unit_torch(east)
    rgba[..., 1] = encode_signed_unit_torch(north)
    rgba[..., 2] = encode_range_torch(height, wave.WAVE_HEIGHT_MIN, wave.WAVE_HEIGHT_MAX)
    rgba[..., 3] = (
        valid & torch.isfinite(east) & torch.isfinite(north) & torch.isfinite(height)
    ).to(torch.uint8) * 255
    return rgba


def pack_vector_rgba_tensor(
    u: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    product: str,
) -> torch.Tensor:
    """Pack a vector product as (east_unit, north_unit, speed, alpha).

    R/G hold the unit direction vector so direction has constant angular
    resolution regardless of speed (matches the wave product). B holds the
    speed magnitude. This avoids the quantization grid that appears when
    R/G hold raw u/v in a wide [-50, 50] (wind) or [-3, 3] (current) range.
    """
    config = vector.PRODUCTS[product]
    speed = torch.sqrt(u * u + v * v)
    inv_speed = torch.where(speed > 0, 1.0 / speed.clamp_min(1e-6), torch.zeros_like(speed))
    east_unit = u * inv_speed
    north_unit = v * inv_speed
    rgba = torch.zeros((*u.shape, 4), device=u.device, dtype=torch.uint8)
    rgba[..., 0] = encode_signed_unit_torch(east_unit)
    rgba[..., 1] = encode_signed_unit_torch(north_unit)
    rgba[..., 2] = encode_range_torch(speed, config.speed_min, config.speed_max)
    rgba[..., 3] = (valid & torch.isfinite(u) & torch.isfinite(v)).to(torch.uint8) * 255
    return rgba


def pack_wave_torch(
    east: torch.Tensor,
    north: torch.Tensor,
    height: torch.Tensor,
    valid: torch.Tensor,
    *,
    device: torch.device | str,
) -> np.ndarray:
    return pack_wave_rgba_tensor(east, north, height, valid).cpu().numpy()


def pack_vector_torch(
    east: torch.Tensor,
    north: torch.Tensor,
    valid: torch.Tensor,
    product: str,
    *,
    device: torch.device | str,
) -> np.ndarray:
    return pack_vector_rgba_tensor(east, north, valid, product).cpu().numpy()


def build_product_zoom_rgba(
    product: str,
    projected: dict[str, torch.Tensor],
    valid: torch.Tensor,
    zoom_levels: tuple[int, ...],
    *,
    tile_size: int = tiles.TILE_SIZE,
) -> dict[int, np.ndarray]:
    """Downsample float layers on-GPU per zoom, then pack to RGBA uint8 numpy."""
    layer_ids = PRODUCT_LAYER_IDS[product]
    source_layers = [projected[layer_id] for layer_id in layer_ids]
    out: dict[int, np.ndarray] = {}
    for zoom in zoom_levels:
        target = tile_size * (2**zoom)
        zoom_layers = [_downsample_float(layer, target) for layer in source_layers]
        zoom_valid = _downsample_bool(valid, target)
        if product == "wave":
            rgba_tensor = pack_wave_rgba_tensor(
                zoom_layers[0], zoom_layers[1], zoom_layers[2], zoom_valid
            )
        else:
            rgba_tensor = pack_vector_rgba_tensor(
                zoom_layers[0], zoom_layers[1], zoom_valid, product
            )
        out[zoom] = rgba_tensor.cpu().numpy()
    return out


def resize_rgba(image_data: np.ndarray, target_zoom: int, tile_size: int = tiles.TILE_SIZE) -> np.ndarray:
    target_size = tile_size * (2**target_zoom)
    image = Image.fromarray(np.ascontiguousarray(image_data), mode="RGBA")
    resized = image.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized)


@dataclass(frozen=True)
class WebPSettings:
    lossless: bool = False
    quality: int = 70
    method: int = 0


@dataclass
class TileBatch:
    """In-flight tile writes for one zoom. Holds a reference to the source RGBA
    so the underlying buffer stays alive until all workers finish."""

    rgba: np.ndarray
    futures: list[Future[None]]

    @property
    def tile_count(self) -> int:
        return len(self.futures)

    def finish(self) -> int:
        for future in self.futures:
            future.result()
        return len(self.futures)


def _encode_tile(
    rgba: np.ndarray,
    zoom: int,
    x_tile: int,
    y_tile: int,
    output_dir: Path,
    settings: WebPSettings,
    tile_size: int,
) -> None:
    tile = rgba[
        y_tile * tile_size : (y_tile + 1) * tile_size,
        x_tile * tile_size : (x_tile + 1) * tile_size,
    ]
    if not tile.flags["C_CONTIGUOUS"]:
        tile = np.ascontiguousarray(tile)
    image = Image.fromarray(tile, mode="RGBA")
    image.save(
        output_dir / str(zoom) / str(x_tile) / f"{y_tile}.webp",
        format="WEBP",
        lossless=settings.lossless,
        quality=settings.quality,
        method=settings.method,
    )


def submit_all_zoom_tiles(
    tile_executor: ThreadPoolExecutor,
    output_root: Path,
    product: str,
    hour: str,
    rgba_by_zoom: dict[int, np.ndarray],
    *,
    zoom_levels: tuple[int, ...],
    settings: WebPSettings,
    tile_size: int = tiles.TILE_SIZE,
) -> list[TileBatch]:
    """Submit one job per tile across all zoom levels. Returns batches whose
    `finish()` blocks until that zoom's tiles are written."""
    output_dir = output_root / product / hour
    output_dir.mkdir(parents=True, exist_ok=True)
    batches: list[TileBatch] = []
    for zoom in sorted(zoom_levels, reverse=True):
        rgba = rgba_by_zoom[zoom]
        tile_count_axis = 2**zoom
        zoom_dir = output_dir / str(zoom)
        for x_tile in range(tile_count_axis):
            (zoom_dir / str(x_tile)).mkdir(parents=True, exist_ok=True)
        futures = [
            tile_executor.submit(
                _encode_tile, rgba, zoom, x_tile, y_tile, output_dir, settings, tile_size
            )
            for x_tile in range(tile_count_axis)
            for y_tile in range(tile_count_axis)
        ]
        batches.append(TileBatch(rgba=rgba, futures=futures))
    return batches


def _channels_for_product(product: str) -> list[dict[str, object]]:
    """Channel decode specs so consumers can map RGBA -> physical values."""
    if product == "wave":
        return [
            {
                "channel": "R",
                "id": "wave_east",
                "min": -1.0,
                "max": 1.0,
                "units": "unit vector",
                "decode": "east = (R / 255) * 2 - 1",
            },
            {
                "channel": "G",
                "id": "wave_north",
                "min": -1.0,
                "max": 1.0,
                "units": "unit vector",
                "decode": "north = (G / 255) * 2 - 1",
            },
            {
                "channel": "B",
                "id": "wave_height",
                "min": wave.WAVE_HEIGHT_MIN,
                "max": wave.WAVE_HEIGHT_MAX,
                "units": "m",
                "decode": (
                    f"height = (B / 255) * ({wave.WAVE_HEIGHT_MAX} - {wave.WAVE_HEIGHT_MIN}) + {wave.WAVE_HEIGHT_MIN}"
                ),
            },
        ]
    cfg = vector.PRODUCTS[product]
    return [
        {
            "channel": "R",
            "id": f"{product}_east",
            "min": -1.0,
            "max": 1.0,
            "units": "unit vector",
            "decode": "east = (R / 255) * 2 - 1",
        },
        {
            "channel": "G",
            "id": f"{product}_north",
            "min": -1.0,
            "max": 1.0,
            "units": "unit vector",
            "decode": "north = (G / 255) * 2 - 1",
        },
        {
            "channel": "B",
            "id": f"{product}_speed",
            "min": cfg.speed_min,
            "max": cfg.speed_max,
            "units": cfg.units,
            "decode": f"speed = (B / 255) * ({cfg.speed_max} - {cfg.speed_min}) + {cfg.speed_min}",
        },
    ]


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
        "channels": _channels_for_product(product),
        "alpha": {"decode": "valid = alpha > 0"},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
