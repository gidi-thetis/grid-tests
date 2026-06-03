from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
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
    east: torch.Tensor,
    north: torch.Tensor,
    valid: torch.Tensor,
    product: str,
) -> torch.Tensor:
    config = vector.PRODUCTS[product]
    speed = torch.sqrt(east * east + north * north)
    rgba = torch.zeros((*east.shape, 4), device=east.device, dtype=torch.uint8)
    rgba[..., 0] = encode_range_torch(east, config.component_min, config.component_max)
    rgba[..., 1] = encode_range_torch(north, config.component_min, config.component_max)
    rgba[..., 2] = encode_range_torch(speed, config.speed_min, config.speed_max)
    rgba[..., 3] = (valid & torch.isfinite(east) & torch.isfinite(north)).to(torch.uint8) * 255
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


def submit_all_zoom_tiles(
    tile_executor: ProcessPoolExecutor,
    output_root: Path,
    product: str,
    hour: str,
    rgba_by_zoom: dict[int, np.ndarray],
    *,
    zoom_levels: tuple[int, ...],
) -> list[wave.SharedTileBatch]:
    output_dir = output_root / product / hour
    output_dir.mkdir(parents=True, exist_ok=True)
    batches: list[wave.SharedTileBatch] = []
    for zoom in sorted(zoom_levels, reverse=True):
        batches.append(wave.submit_zoom_tiles(tile_executor, rgba_by_zoom[zoom], zoom, output_dir))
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
