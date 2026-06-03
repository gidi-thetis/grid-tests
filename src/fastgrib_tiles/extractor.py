from __future__ import annotations

import mmap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import imagecodecs
import numpy as np
import torch

import fastgrib_native


DEFAULT_LAYER_ORDER = ("wave_mwd", "wave_swh", "wind_10u", "wind_10v", "current_u", "current_v")


def best_torch_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def native_scan_hour(base_cache_dir: str | Path, hour: str) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    hour_dir = Path(base_cache_dir) / hour
    for grib_path in sorted(hour_dir.glob("*.grib2")):
        for row in fastgrib_native.index_file(str(grib_path), True):
            layer_id = row["targetId"]
            if layer_id and layer_id not in selected:
                selected[layer_id] = dict(row)
    missing = [layer_id for layer_id in DEFAULT_LAYER_ORDER if layer_id not in selected]
    if missing:
        raise RuntimeError(f"Missing target layer(s) in {hour_dir}: {', '.join(missing)}")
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


def scale_and_expand_tensor(
    row: dict[str, Any],
    decoded: np.ndarray,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    target_device = torch.device(device) if device is not None else best_torch_device()
    raw = torch.from_numpy(np.asarray(decoded).reshape(-1)).to(device=target_device, dtype=torch.float32)
    binary_scale = float(2.0 ** int(row["binaryScaleFactor"]))
    decimal_scale = float(10.0 ** int(row["decimalScaleFactor"]))
    values = (float(row["referenceValue"]) + raw * binary_scale) / decimal_scale

    ni = int(row["Ni"])
    nj = int(row["Nj"])
    full_count = ni * nj
    if not row["bitmapPresent"]:
        return values.reshape(nj, ni)

    indices_np = fastgrib_native.bitmap_indices(
        row["sourceFile"],
        int(row["section6Offset"]),
        int(row["section6Length"]),
        full_count,
    )
    indices = torch.from_numpy(np.asarray(indices_np)).to(device=target_device, dtype=torch.int64)
    full = torch.full((full_count,), float("nan"), device=target_device, dtype=torch.float32)
    full[indices] = values
    return full.reshape(nj, ni)


def scale_and_expand(
    row: dict[str, Any],
    decoded: np.ndarray,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray:
    return scale_and_expand_tensor(row, decoded, device=device).cpu().numpy()


def decode_layer_tensor(
    row: dict[str, Any],
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    decode_started = time.perf_counter()
    decoded = decode_codestream(row)
    decode_seconds = time.perf_counter() - decode_started

    scale_started = time.perf_counter()
    values = scale_and_expand_tensor(row, decoded, device=device)
    scale_seconds = time.perf_counter() - scale_started
    return values, {"jpeg2000Decode": decode_seconds, "scaleExpand": scale_seconds}


def decode_layer(
    row: dict[str, Any],
    *,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    tensor, timings = decode_layer_tensor(row, device=device)
    return tensor.cpu().numpy(), timings


def _layer_summary(tensor_shape: tuple[int, ...], elapsed: float, timings: dict[str, float]) -> dict[str, Any]:
    return {
        "elapsedSeconds": elapsed,
        "timings": timings,
        "shape": list(tensor_shape),
        "dtype": "float32",
    }


def decode_hour_tensors(
    base_cache_dir: str | Path,
    hour: str,
    *,
    layer_order: tuple[str, ...] = DEFAULT_LAYER_ORDER,
    device: torch.device | str | None = None,
    max_workers: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Decode an hour's layers in parallel and return on-device float32 tensors."""
    started = time.perf_counter()
    scan_started = time.perf_counter()
    layers = native_scan_hour(base_cache_dir, hour)
    scan_seconds = time.perf_counter() - scan_started

    workers = max_workers if max_workers is not None else len(layer_order)
    workers = max(1, min(workers, len(layer_order)))

    def _decode(layer_id: str) -> tuple[str, torch.Tensor, dict[str, float], float]:
        layer_started = time.perf_counter()
        tensor, timings = decode_layer_tensor(layers[layer_id], device=device)
        return layer_id, tensor, timings, time.perf_counter() - layer_started

    tensors: dict[str, torch.Tensor] = {}
    layer_results: dict[str, Any] = {}
    if workers == 1:
        for layer_id in layer_order:
            _, tensor, timings, elapsed = _decode(layer_id)
            tensors[layer_id] = tensor
            layer_results[layer_id] = _layer_summary(tuple(tensor.shape), elapsed, timings)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for layer_id, tensor, timings, elapsed in executor.map(_decode, layer_order):
                tensors[layer_id] = tensor
                layer_results[layer_id] = _layer_summary(tuple(tensor.shape), elapsed, timings)

    return tensors, {
        "elapsedSeconds": time.perf_counter() - started,
        "scanSeconds": scan_seconds,
        "layers": layer_results,
    }


def decode_hour(
    base_cache_dir: str | Path,
    hour: str,
    *,
    layer_order: tuple[str, ...] = DEFAULT_LAYER_ORDER,
    device: torch.device | str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    tensors, result = decode_hour_tensors(
        base_cache_dir, hour, layer_order=layer_order, device=device
    )
    arrays = {layer_id: tensor.cpu().numpy() for layer_id, tensor in tensors.items()}
    return arrays, result
