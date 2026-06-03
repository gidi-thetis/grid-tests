from __future__ import annotations

import math
import os
import time
from pathlib import Path
from concurrent.futures import Future, ProcessPoolExecutor
from collections import defaultdict, deque
from dataclasses import dataclass
from multiprocessing import get_context, shared_memory
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pygrib
from PIL import Image
import torch
import torch.nn.functional as F


GRIB_PATTERNS = ("*.grib", "*.grb", "*.grib2", "*.grb2")
ZOOM_LEVELS = tuple(
    sorted(int(zoom.strip()) for zoom in os.getenv("ZOOM_LEVELS", "2,3,4").split(",") if zoom.strip())
)
MAX_ZOOM_LEVEL = max(ZOOM_LEVELS)
TILE_SIZE = 256
OUTPUT_DIRNAME = os.getenv("OUTPUT_DIRNAME", "output_tiles")
DEFAULT_BUNDLE_DIR = Path("s3_downloads/2026-06-02_00_00_00/f000")
INPUT_PATH = Path(os.getenv("GRIB_INPUT_PATH", str(DEFAULT_BUNDLE_DIR)))
CACHE_DIR = Path(os.getenv("CACHE_DIR", ".cache"))
SMOOTHING_PASSES = 4
OUTPUT_FORMAT = os.getenv("OUTPUT_FORMAT", "WEBP")  # WEBP, PNG, or JPEG
WEBP_LOSSLESS = False
WEBP_QUALITY = 78
WEBP_METHOD = 2
PNG_COMPRESS_LEVEL = int(os.getenv("PNG_COMPRESS_LEVEL", "1"))
PNG_OPTIMIZE = os.getenv("PNG_OPTIMIZE", "0") == "1"
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "85"))
MAX_MESSAGES = int(os.getenv("MAX_MESSAGES", "0"))  # 0 means process all messages.
TILE_WORKERS = max(1, int(os.getenv("TILE_WORKERS", str(min(32, max(4, os.cpu_count() or 8))))))
MAX_PENDING_TILE_LAYERS = max(1, int(os.getenv("MAX_PENDING_TILE_LAYERS", "6")))
DECODE_WORKERS = max(1, int(os.getenv("DECODE_WORKERS", "6")))
MAX_PENDING_DECODE_LAYERS = max(1, int(os.getenv("MAX_PENDING_DECODE_LAYERS", "8")))
PROCESS_START_METHOD = os.getenv("PROCESS_START_METHOD", "fork")


_DECODE_GRIB_FILES: dict[str, Any] = {}


@dataclass
class LayerJob:
    layer_number: int
    grib_path: Path
    message_number: int
    message: Any
    layer_key: tuple[str, ...]
    source_bundle: str
    layer_name: str


class StageTimer:
    """Simple timing collector for performance analysis."""

    def __init__(self) -> None:
        self._active: dict[str, float] = {}
        self.totals: dict[str, float] = defaultdict(float)

    def start(self, name: str) -> None:
        self._active[name] = time.perf_counter()

    def stop(self, name: str) -> float:
        started = self._active.pop(name, None)
        if started is None:
            return 0.0
        elapsed = time.perf_counter() - started
        self.totals[name] += elapsed
        return elapsed


class ProjectionCache:
    """Cache projected source grid -> pixel mapping across messages."""

    def __init__(self) -> None:
        self._key: tuple[int, int, str, int] | None = None
        self.geo_valid_mask: torch.Tensor | None = None
        self.flat_idx_all: torch.Tensor | None = None

    def prepare(
        self, message: Any, map_size: int, device: torch.device, timer: StageTimer | None = None
    ) -> None:
        key = (
            int(getattr(message, "Nx", 0) or 0),
            int(getattr(message, "Ny", 0) or 0),
            str(getattr(message, "gridType", "unknown")),
            map_size,
        )
        if self._key == key and self.geo_valid_mask is not None and self.flat_idx_all is not None:
            return
        if timer is not None:
            timer.start("cache_prepare")
        cache_path = CACHE_DIR / f"projection_{key[0]}x{key[1]}_{key[2]}_z{map_size}.npz"
        if cache_path.exists():
            if timer is not None:
                timer.start("projection_cache_load")
            cached = np.load(cache_path)
            self.geo_valid_mask = torch.from_numpy(cached["geo_valid_mask"]).to(device=device)
            self.flat_idx_all = torch.from_numpy(cached["flat_idx_all"]).to(device=device)
            self._key = key
            if timer is not None:
                timer.stop("projection_cache_load")
                timer.stop("cache_prepare")
            return

        lats_np, lons_np = message.latlons()
        lats = torch.from_numpy(lats_np.astype(np.float32, copy=False)).to(device=device).reshape(-1)
        lons = torch.from_numpy(lons_np.astype(np.float32, copy=False)).to(device=device).reshape(-1)
        geo_valid = torch.isfinite(lats) & torch.isfinite(lons)
        x_idx, y_idx = latlon_to_pixel_xy(lats, lons, map_size)
        self.flat_idx_all = y_idx * map_size + x_idx
        self.geo_valid_mask = geo_valid
        self._key = key
        if timer is not None:
            timer.start("projection_cache_save")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            geo_valid_mask=self.geo_valid_mask.cpu().numpy(),
            flat_idx_all=self.flat_idx_all.cpu().numpy(),
        )
        if timer is not None:
            timer.stop("projection_cache_save")
        if timer is not None:
            timer.stop("cache_prepare")


def find_grib_file(directory: Path) -> Path:
    """Find the first GRIB file in a directory."""
    for pattern in GRIB_PATTERNS:
        matches = sorted(directory.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"No GRIB file found in {directory}. "
        f"Looked for: {', '.join(GRIB_PATTERNS)}"
    )


def find_grib_files(input_path: Path) -> list[Path]:
    """Find GRIB files from either a single file or a flat directory."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        matches: list[Path] = []
        for pattern in GRIB_PATTERNS:
            matches.extend(input_path.glob(pattern))
        if matches:
            return sorted(set(matches))
    return [find_grib_file(Path.cwd())]


def sanitize_path_part(value: str) -> str:
    """Keep output layer directory names readable and filesystem-safe."""
    safe = []
    for char in value.lower():
        if char.isalnum():
            safe.append(char)
        elif char in ("-", "_", "."):
            safe.append(char)
        else:
            safe.append("-")
    return "".join(safe).strip("-") or "unknown"


def bundle_name_from_path(path: Path) -> str:
    parts = path.stem.split(".")
    if len(parts) >= 5:
        return parts[4]
    return path.stem


def layer_identity_key(message: Any) -> tuple[str, ...]:
    """Stable metadata key for skipping duplicate layers across bundles."""
    keys = (
        "shortName",
        "name",
        "parameterName",
        "discipline",
        "parameterCategory",
        "parameterNumber",
        "productDefinitionTemplateNumber",
        "typeOfLevel",
        "level",
        "typeOfFirstFixedSurface",
        "scaledValueOfFirstFixedSurface",
        "typeOfSecondFixedSurface",
        "scaledValueOfSecondFixedSurface",
        "forecastTime",
        "stepRange",
        "validDate",
        "gridType",
        "Nx",
        "Ny",
    )
    return tuple(str(getattr(message, key, "N/A")) for key in keys)


def layer_output_name(layer_number: int, source_bundle: str, message: Any) -> str:
    short_name = sanitize_path_part(str(getattr(message, "shortName", "unknown")))
    level = sanitize_path_part(str(getattr(message, "typeOfLevel", "level")))
    level_value = sanitize_path_part(str(getattr(message, "level", "0")))
    bundle = sanitize_path_part(source_bundle)
    return f"layer_{layer_number:03d}_{bundle}_{short_name}_{level}_{level_value}"


def message_metadata(message: Any) -> dict[str, Any]:
    """Collect useful metadata from a GRIB message."""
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
    )
    metadata: dict[str, Any] = {}
    for key in keys:
        metadata[key] = getattr(message, key, "N/A")
    return metadata


def message_to_numpy(message: Any) -> np.ndarray:
    """Convert GRIB message data to a NumPy array."""
    values = message.values
    # pygrib can return masked arrays for missing values.
    if np.ma.isMaskedArray(values):
        return np.asarray(values.filled(np.nan))
    return np.asarray(values)


def decode_message_to_shared(
    grib_path: str,
    message_number: int,
    shm_name: str,
    shape: tuple[int, ...],
    dtype_name: str,
) -> float:
    """Decode one GRIB message into a parent-owned shared-memory buffer."""
    started = time.perf_counter()
    grib_file = _DECODE_GRIB_FILES.get(grib_path)
    if grib_file is None:
        grib_file = pygrib.open(grib_path)
        _DECODE_GRIB_FILES[grib_path] = grib_file
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        message = grib_file.message(message_number)
        values = message.codedValues
        shared_values = np.ndarray(shape, dtype=np.dtype(dtype_name), buffer=shm.buf)
        shared_flat = shared_values.reshape(-1)
        if values.size == shared_flat.size:
            np.copyto(shared_flat, values, casting="unsafe")
        else:
            full_values = message_to_numpy(message)
            np.copyto(shared_values, full_values.reshape(shape), casting="unsafe")
    finally:
        shm.close()
    return time.perf_counter() - started


@dataclass
class DecodedMessage:
    grib_path: Path
    message_number: int
    future: Future[float]
    shm: shared_memory.SharedMemory
    shape: tuple[int, ...]
    dtype: np.dtype
    submitted_at: float

    def finish(self) -> tuple[np.ndarray, float, float]:
        decode_sec = self.future.result()
        wait_sec = time.perf_counter() - self.submitted_at
        values = np.ndarray(self.shape, dtype=self.dtype, buffer=self.shm.buf)
        return values, decode_sec, wait_sec

    def close(self) -> None:
        self.shm.close()
        self.shm.unlink()


def submit_decode_message(
    executor: ProcessPoolExecutor, grib_path: Path, message_number: int, message: Any
) -> DecodedMessage:
    """Queue GRIB value decoding for one message into shared memory."""
    shape = (int(message.Ny), int(message.Nx))
    dtype = np.dtype(np.float32)
    shm = shared_memory.SharedMemory(create=True, size=math.prod(shape) * dtype.itemsize)
    future = executor.submit(
        decode_message_to_shared,
        str(grib_path),
        message_number,
        shm.name,
        shape,
        dtype.name,
    )
    return DecodedMessage(
        grib_path=grib_path,
        message_number=message_number,
        future=future,
        shm=shm,
        shape=shape,
        dtype=dtype,
        submitted_at=time.perf_counter(),
    )


def pick_torch_device() -> torch.device:
    """Prefer Apple GPU (MPS) on macOS, fallback to CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def latlon_to_pixel_xy(
    lat: torch.Tensor, lon: torch.Tensor, map_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized Web Mercator projection from lat/lon to pixel indices."""
    lon = ((lon + 180.0) % 360.0) - 180.0
    lat = torch.clamp(lat, -85.05112878, 85.05112878)
    sin_lat = torch.sin(torch.deg2rad(lat))
    x = ((lon + 180.0) / 360.0) * map_size
    y = (0.5 - torch.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)) * map_size
    x_idx = torch.clamp(x.floor().to(torch.int64), 0, map_size - 1)
    y_idx = torch.clamp(y.floor().to(torch.int64), 0, map_size - 1)
    return x_idx, y_idx


def apply_colormap(normalized: torch.Tensor) -> torch.Tensor:
    """Map normalized [0,1] values to RGB (blue->cyan->green->yellow->red)."""
    x = torch.clamp(normalized, 0.0, 1.0)

    r = torch.zeros_like(x)
    g = torch.zeros_like(x)
    b = torch.zeros_like(x)

    seg0 = x < 0.25
    seg1 = (x >= 0.25) & (x < 0.5)
    seg2 = (x >= 0.5) & (x < 0.75)
    seg3 = x >= 0.75

    # [0.00, 0.25): blue -> cyan
    t0 = x / 0.25
    r = torch.where(seg0, torch.zeros_like(x), r)
    g = torch.where(seg0, t0, g)
    b = torch.where(seg0, torch.ones_like(x), b)

    # [0.25, 0.50): cyan -> green
    t1 = (x - 0.25) / 0.25
    r = torch.where(seg1, torch.zeros_like(x), r)
    g = torch.where(seg1, torch.ones_like(x), g)
    b = torch.where(seg1, 1.0 - t1, b)

    # [0.50, 0.75): green -> yellow
    t2 = (x - 0.5) / 0.25
    r = torch.where(seg2, t2, r)
    g = torch.where(seg2, torch.ones_like(x), g)
    b = torch.where(seg2, torch.zeros_like(x), b)

    # [0.75, 1.00]: yellow -> red
    t3 = (x - 0.75) / 0.25
    r = torch.where(seg3, torch.ones_like(x), r)
    g = torch.where(seg3, 1.0 - t3, g)
    b = torch.where(seg3, torch.zeros_like(x), b)

    rgb = torch.stack((r, g, b), dim=-1)
    return (rgb * 255.0).to(torch.uint8)


def smooth_with_mask(
    value_4d: torch.Tensor, mask_4d: torch.Tensor, passes: int
) -> torch.Tensor:
    """Masked Gaussian-like smoothing that keeps nodata from bleeding in."""
    if passes <= 0:
        return value_4d
    gaussian5 = torch.tensor(
        [
            [1.0, 4.0, 6.0, 4.0, 1.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [6.0, 24.0, 36.0, 24.0, 6.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [1.0, 4.0, 6.0, 4.0, 1.0],
        ],
        device=value_4d.device,
        dtype=torch.float32,
    ).reshape(1, 1, 5, 5)
    gaussian5 = gaussian5 / gaussian5.sum()
    out = value_4d
    for _ in range(passes):
        num = F.conv2d(out * mask_4d, gaussian5, padding=2)
        den = F.conv2d(mask_4d, gaussian5, padding=2)
        out = num / torch.clamp(den, min=1e-6)
    return out


def rasterize_message_to_global_rgba(
    message: Any,
    zoom: int,
    zoom_levels: tuple[int, ...],
    device: torch.device,
    projection_cache: ProjectionCache,
    values_np: np.ndarray | None = None,
) -> tuple[dict[int, np.ndarray], bool, np.ndarray, dict[str, float]]:
    """Project one GRIB message to a global RGBA image for the zoom level."""
    timer = StageTimer()
    timer.start("raster_total")

    map_size = TILE_SIZE * (2**zoom)
    projection_cache.prepare(message, map_size, device, timer=timer)
    if projection_cache.geo_valid_mask is None or projection_cache.flat_idx_all is None:
        timer.stop("raster_total")
        return (
            {zoom: np.zeros((map_size, map_size, 3), dtype=np.uint8)},
            False,
            np.empty((0,), dtype=np.float32),
            dict(timer.totals),
        )

    if values_np is None:
        timer.start("read_values")
        values_np = message_to_numpy(message).astype(np.float32, copy=False)
        timer.stop("read_values")
    else:
        values_np = values_np.astype(np.float32, copy=False)

    timer.start("to_device")
    values = torch.from_numpy(values_np).to(device=device, dtype=torch.float32).reshape(-1)
    timer.stop("to_device")

    timer.start("filter_valid")
    valid = torch.isfinite(values) & projection_cache.geo_valid_mask
    values = values[valid]
    timer.stop("filter_valid")

    timer.start("project_latlon")
    flat_idx = projection_cache.flat_idx_all[valid]
    flat_size = map_size * map_size
    timer.stop("project_latlon")

    timer.start("scatter_accumulate")
    sum_grid = torch.zeros(flat_size, device=device, dtype=torch.float32)
    count_grid = torch.zeros(flat_size, device=device, dtype=torch.float32)
    ones = torch.ones_like(values, dtype=torch.float32)

    sum_grid.scatter_add_(0, flat_idx, values)
    count_grid.scatter_add_(0, flat_idx, ones)
    timer.stop("scatter_accumulate")

    timer.start("reshape_and_mask")
    value_grid = (sum_grid / torch.clamp(count_grid, min=1.0)).reshape(map_size, map_size)
    hit_count_grid = count_grid.reshape(map_size, map_size)
    hit_mask = hit_count_grid > 0
    timer.stop("reshape_and_mask")
    if not torch.any(hit_mask):
        timer.stop("raster_total")
        return (
            {zoom: np.zeros((map_size, map_size, 3), dtype=np.uint8)},
            False,
            values_np,
            dict(timer.totals),
        )

    # Fill gaps from neighboring pixels to avoid sparse checkerboard rendering.
    timer.start("gap_fill")
    value_4d = value_grid.unsqueeze(0).unsqueeze(0)
    mask_4d = hit_mask.to(torch.float32).unsqueeze(0).unsqueeze(0)
    kernel = torch.ones((1, 1, 3, 3), device=device, dtype=torch.float32)
    for _ in range(6):
        neighbor_value_sum = F.conv2d(value_4d * mask_4d, kernel, padding=1)
        neighbor_count = F.conv2d(mask_4d, kernel, padding=1)
        fill_mask = (mask_4d == 0) & (neighbor_count > 0)
        fill_values = neighbor_value_sum / torch.clamp(neighbor_count, min=1.0)
        value_4d = torch.where(fill_mask, fill_values, value_4d)
        mask_4d = torch.where(fill_mask, torch.ones_like(mask_4d), mask_4d)
    timer.stop("gap_fill")

    # Stronger smoothing pass to reduce blocky/isoline artifacts.
    timer.start("smoothing")
    value_4d = smooth_with_mask(value_4d, mask_4d, passes=SMOOTHING_PASSES)
    timer.stop("smoothing")

    timer.start("normalize_values")
    filled_grid = value_4d.squeeze(0).squeeze(0)
    filled_mask = mask_4d.squeeze(0).squeeze(0) > 0

    finite_values = filled_grid[filled_mask]
    lo = torch.quantile(finite_values, 0.02)
    hi = torch.quantile(finite_values, 0.98)
    denom = torch.clamp(hi - lo, min=1e-6)
    normalized = torch.clamp((filled_grid - lo) / denom, 0.0, 1.0)
    gray = (normalized * 255.0).to(torch.uint8)
    gray_rgb = gray.unsqueeze(-1).expand(-1, -1, 3)
    timer.stop("normalize_values")

    timer.start("rgba_pack")
    fully_opaque = bool(torch.all(filled_mask))
    if fully_opaque:
        image_tensor = gray_rgb
    else:
        rgba = torch.zeros((map_size, map_size, 4), device=device, dtype=torch.uint8)
        rgba[..., :3] = gray_rgb
        rgba[..., 3] = filled_mask.to(torch.uint8) * 255
        image_tensor = rgba
    out_by_zoom: dict[int, np.ndarray] = {}
    for target_zoom in sorted(zoom_levels, reverse=True):
        if target_zoom == zoom:
            out_by_zoom[target_zoom] = image_tensor.cpu().numpy()
            continue
        timer.start("downsample_zoom")
        target_size = TILE_SIZE * (2**target_zoom)
        nchw = image_tensor.permute(2, 0, 1).unsqueeze(0).to(torch.float32)
        resized = F.interpolate(
            nchw,
            size=(target_size, target_size),
            mode="bilinear",
            align_corners=False,
        )
        out_by_zoom[target_zoom] = resized.squeeze(0).permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        timer.stop("downsample_zoom")
    timer.stop("rgba_pack")
    timer.stop("raster_total")
    return out_by_zoom, (not fully_opaque), values_np, dict(timer.totals)


def write_tile_from_shared(
    args: tuple[str, tuple[int, ...], str, int, int, int, str, str, bool]
) -> None:
    """Save one compressed tile from a shared layer buffer."""
    (
        shm_name,
        shape,
        dtype_name,
        zoom,
        x_tile,
        y_tile,
        layer_dir_name,
        output_format,
        has_alpha,
    ) = args
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        image_data = np.ndarray(shape, dtype=np.dtype(dtype_name), buffer=shm.buf)
        tile = image_data[
            y_tile * TILE_SIZE : (y_tile + 1) * TILE_SIZE,
            x_tile * TILE_SIZE : (x_tile + 1) * TILE_SIZE,
        ]
        # Tile views are strided by the global image width; make the one small
        # contiguous copy the encoder needs instead of copying the whole layer.
        tile = np.ascontiguousarray(tile)
    finally:
        shm.close()
    out_dir = Path(layer_dir_name) / str(zoom) / str(x_tile)
    out_dir.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(tile, mode="RGBA" if has_alpha else "RGB")
    if output_format.upper() == "WEBP":
        out_path = out_dir / f"{y_tile}.webp"
        image.save(
            out_path,
            format="WEBP",
            lossless=WEBP_LOSSLESS,
            quality=WEBP_QUALITY,
            method=WEBP_METHOD,
        )
    elif output_format.upper() in ("JPG", "JPEG") and not has_alpha:
        out_path = out_dir / f"{y_tile}.jpg"
        image.save(out_path, format="JPEG", quality=JPEG_QUALITY, optimize=False)
    else:
        out_path = out_dir / f"{y_tile}.png"
        image.save(
            out_path,
            format="PNG",
            optimize=PNG_OPTIMIZE,
            compress_level=PNG_COMPRESS_LEVEL,
        )


def resize_global_image_for_zoom(
    image_data: np.ndarray, source_zoom: int, target_zoom: int, has_alpha: bool
) -> np.ndarray:
    """Downsample a rendered global image from source zoom to target zoom."""
    if target_zoom == source_zoom:
        return image_data
    target_size = TILE_SIZE * (2**target_zoom)
    mode = "RGBA" if has_alpha else "RGB"
    image = Image.fromarray(np.ascontiguousarray(image_data), mode=mode)
    resized = image.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized)


@dataclass
class TileWriteBatch:
    futures: list[Future[None]]
    shm: shared_memory.SharedMemory
    started: float
    tile_count: int
    layer_dir: Path

    def finish(self) -> tuple[int, float]:
        try:
            for future in self.futures:
                future.result()
            elapsed = time.perf_counter() - self.started
            return self.tile_count, elapsed
        finally:
            self.shm.close()
            self.shm.unlink()


def submit_zoom_tiles_shared(
    executor: ProcessPoolExecutor,
    image_data: np.ndarray,
    zoom: int,
    layer_dir: Path,
    output_format: str,
    has_alpha: bool,
) -> TileWriteBatch:
    """Queue all z/x/y tiles for one layer using shared memory."""
    started = time.perf_counter()
    image_data = np.ascontiguousarray(image_data)
    shm = shared_memory.SharedMemory(create=True, size=image_data.nbytes)
    shared_image = np.ndarray(image_data.shape, dtype=image_data.dtype, buffer=shm.buf)
    np.copyto(shared_image, image_data)

    tile_count_axis = 2**zoom
    for x_tile in range(tile_count_axis):
        (layer_dir / str(zoom) / str(x_tile)).mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, tuple[int, ...], str, int, int, int, str, str, bool]] = [
        (
            shm.name,
            image_data.shape,
            image_data.dtype.name,
            zoom,
            x_tile,
            y_tile,
            str(layer_dir),
            output_format,
            has_alpha,
        )
        for x_tile in range(tile_count_axis)
        for y_tile in range(tile_count_axis)
    ]
    futures = [executor.submit(write_tile_from_shared, job) for job in jobs]
    return TileWriteBatch(
        futures=futures,
        shm=shm,
        started=started,
        tile_count=len(jobs),
        layer_dir=layer_dir,
    )


def main() -> None:
    run_timer = StageTimer()
    run_timer.start("run_total")
    current_dir = Path.cwd()
    input_path = INPUT_PATH if INPUT_PATH.is_absolute() else current_dir / INPUT_PATH
    run_timer.start("find_grib_files")
    grib_paths = find_grib_files(input_path)
    run_timer.stop("find_grib_files")
    output_root = current_dir / OUTPUT_DIRNAME
    run_timer.start("prepare_output_dir")
    output_root.mkdir(parents=True, exist_ok=True)
    run_timer.stop("prepare_output_dir")
    run_timer.start("pick_device")
    device = pick_torch_device()
    run_timer.stop("pick_device")
    print(f"Opening {len(grib_paths)} GRIB file(s) from: {input_path}")
    for grib_path in grib_paths:
        print(f"  {grib_path.name}")
    print(f"Using compute device: {device}")
    print(
        f"Generating tiles at zooms={','.join(str(zoom) for zoom in ZOOM_LEVELS)} "
        f"(raster zoom={MAX_ZOOM_LEVEL}) into: {output_root}"
    )
    print(
        f"Tile encoding: {TILE_WORKERS} process workers, "
        f"max {MAX_PENDING_TILE_LAYERS} tile batch(es) queued"
    )
    print(
        f"GRIB decode: {DECODE_WORKERS} process workers, "
        f"max {MAX_PENDING_DECODE_LAYERS} layer(s) queued"
    )
    print(f"Process start method: {PROCESS_START_METHOD}")

    layer_summaries: list[tuple[str, str, tuple[int, ...], np.dtype]] = []
    total_tiles = 0
    perf_totals: dict[str, float] = defaultdict(float)
    projection_cache = ProjectionCache()
    run_timer.start("open_grib")
    grib_files: list[tuple[Path, Any]] = [
        (grib_path, pygrib.open(str(grib_path))) for grib_path in grib_paths
    ]
    run_timer.stop("open_grib")
    pending_tile_batches: deque[TileWriteBatch] = deque()
    pending_decodes: deque[DecodedMessage] = deque()
    seen_layers: dict[tuple[str, ...], LayerJob] = {}
    duplicate_layers: list[tuple[Path, int, LayerJob]] = []
    layer_jobs: list[LayerJob] = []
    for grib_path, grib_file in grib_files:
        source_bundle = bundle_name_from_path(grib_path)
        for message_number in range(1, int(grib_file.messages) + 1):
            message = grib_file.message(message_number)
            layer_key = layer_identity_key(message)
            existing = seen_layers.get(layer_key)
            if existing is not None:
                duplicate_layers.append((grib_path, message_number, existing))
                continue
            layer_number = len(layer_jobs) + 1
            job = LayerJob(
                layer_number=layer_number,
                grib_path=grib_path,
                message_number=message_number,
                message=message,
                layer_key=layer_key,
                source_bundle=source_bundle,
                layer_name=layer_output_name(layer_number, source_bundle, message),
            )
            seen_layers[layer_key] = job
            layer_jobs.append(job)
            if MAX_MESSAGES > 0 and len(layer_jobs) >= MAX_MESSAGES:
                break
        if MAX_MESSAGES > 0 and len(layer_jobs) >= MAX_MESSAGES:
            break

    print(
        f"Discovered {len(layer_jobs)} unique layer(s); "
        f"skipped {len(duplicate_layers)} duplicate layer(s)."
    )
    for grib_path, message_number, existing in duplicate_layers[:10]:
        print(
            f"  duplicate skipped: {grib_path.name}#{message_number} "
            f"matches {existing.grib_path.name}#{existing.message_number}"
        )
    if len(duplicate_layers) > 10:
        print(f"  ... {len(duplicate_layers) - 10} more duplicate(s)")

    def finish_oldest_tile_batch() -> None:
        nonlocal total_tiles
        batch = pending_tile_batches.popleft()
        tiles_written, tile_write_sec = batch.finish()
        perf_totals["tile_write_parallel"] += tile_write_sec
        total_tiles += tiles_written
        print(
            f"  tiles written: {tiles_written} ({batch.layer_dir}) "
            f"in {tile_write_sec:.3f}s"
        )

    try:
        process_context = get_context(PROCESS_START_METHOD)
        with (
            ProcessPoolExecutor(
                max_workers=DECODE_WORKERS, mp_context=process_context
            ) as decode_executor,
            ProcessPoolExecutor(
                max_workers=TILE_WORKERS, mp_context=process_context
            ) as tile_executor,
        ):
            next_decode = 0

            def submit_decode_backlog() -> None:
                nonlocal next_decode
                while (
                    next_decode < len(layer_jobs)
                    and len(pending_decodes) < MAX_PENDING_DECODE_LAYERS
                ):
                    decode_job = layer_jobs[next_decode]
                    pending_decodes.append(
                        submit_decode_message(
                            decode_executor,
                            decode_job.grib_path,
                            decode_job.message_number,
                            decode_job.message,
                        )
                    )
                    next_decode += 1

            submit_decode_backlog()
            for job in layer_jobs:
                msg_started = time.perf_counter()
                print(
                    f"\nLayer #{job.layer_number}: "
                    f"{job.grib_path.name} message #{job.message_number}"
                )
                message = job.message
                for key, value in message_metadata(message).items():
                    print(f"  {key}: {value}")
                decoded = pending_decodes.popleft()
                if (
                    decoded.grib_path != job.grib_path
                    or decoded.message_number != job.message_number
                ):
                    raise RuntimeError(
                        f"Decoded {decoded.grib_path.name}#{decoded.message_number}, "
                        f"expected {job.grib_path.name}#{job.message_number}"
                    )
                values_np, decode_sec, decode_wall_sec = decoded.finish()
                submit_decode_backlog()
                perf_totals["decode_values_worker"] += decode_sec
                perf_totals["decode_values_wall"] += decode_wall_sec
                try:
                    images_by_zoom, has_alpha, layer_values, raster_times = (
                        rasterize_message_to_global_rgba(
                            message=message,
                            zoom=MAX_ZOOM_LEVEL,
                            zoom_levels=ZOOM_LEVELS,
                            device=device,
                            projection_cache=projection_cache,
                            values_np=values_np,
                        )
                    )
                    for name, sec in raster_times.items():
                        perf_totals[name] += sec
                    layer_dir = output_root / job.layer_name
                    tiles_queued = 0
                    for zoom in sorted(ZOOM_LEVELS, reverse=True):
                        zoom_image = images_by_zoom[zoom]
                        tile_batch = submit_zoom_tiles_shared(
                            tile_executor,
                            zoom_image,
                            zoom,
                            layer_dir,
                            OUTPUT_FORMAT,
                            has_alpha=has_alpha,
                        )
                        pending_tile_batches.append(tile_batch)
                        tiles_queued += tile_batch.tile_count
                    layer_summaries.append(
                        (
                            job.layer_name,
                            job.grib_path.name,
                            layer_values.shape,
                            layer_values.dtype,
                        )
                    )
                finally:
                    decoded.close()
                msg_total = time.perf_counter() - msg_started
                perf_totals["message_submit_total"] += msg_total
                print(
                    f"  tiles queued: {tiles_queued} "
                    f"({len(ZOOM_LEVELS)} zooms, {layer_dir})"
                )
                print(
                    f"  timing: message_submit={msg_total:.3f}s "
                    f"(decode={decode_sec:.3f}s, "
                    f"raster={raster_times.get('raster_total', 0.0):.3f}s)"
                )
                while len(pending_tile_batches) >= MAX_PENDING_TILE_LAYERS:
                    finish_oldest_tile_batch()

            while pending_tile_batches:
                finish_oldest_tile_batch()
    finally:
        run_timer.start("close_grib")
        for _, grib_file in grib_files:
            grib_file.close()
        run_timer.stop("close_grib")

    print(f"\nProcessed {len(layer_summaries)} layer(s).")
    for idx, (layer_name, source_file, shape, dtype) in enumerate(layer_summaries, start=1):
        print(f"  Layer {idx} {layer_name} from {source_file} shape={shape}, dtype={dtype}")
    print(f"\nTotal compressed tiles written: {total_tiles}")
    print(f"Tile format: {OUTPUT_FORMAT.upper()}")
    run_timer.stop("run_total")
    for name, sec in run_timer.totals.items():
        perf_totals[name] += sec

    print("\nPerformance summary (seconds):")
    for name, sec in sorted(perf_totals.items(), key=lambda item: item[1], reverse=True):
        print(f"  {name}: {sec:.3f}")


if __name__ == "__main__":
    main()
