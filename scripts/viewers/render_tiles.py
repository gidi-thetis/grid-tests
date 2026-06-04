"""Render stitched tile output side-by-side with a pygrib reference.

Stitches all WebP tiles for one (hour, product, zoom) into a Mercator array,
decodes the RGBA back to physical values per the channel metadata, renders a
styled visualization, and compares numerically against a fresh pygrib decode of
the same hour reprojected to lat/lon.

Usage:
    python scripts/viewers/render_tiles.py \
        --tiles-root output/combined_fastgrib_pipeline_tiles \
        --grib-dir s3_downloads/2026-06-02_00_00_00/f000 \
        --hour f000 --product wave --zoom 4 \
        --output-dir output/tile_verification
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pygrib
from PIL import Image

TILE_SIZE = 256


@dataclass
class ProductSpec:
    grib_selectors: dict[str, dict[str, str]]
    title: str
    channel_decoder: str  # "wave" | "vector"
    physical_quantity: str  # what the heatmap shows


PRODUCT_SPECS = {
    "wave": ProductSpec(
        grib_selectors={
            "mwd": {"shortName": "mwd"},
            "swh": {"shortName": "swh"},
        },
        title="Significant wave height (m) + propagation direction",
        channel_decoder="wave",
        physical_quantity="height (m)",
    ),
    "wind": ProductSpec(
        grib_selectors={
            "u": {"shortName": "10u"},
            "v": {"shortName": "10v"},
        },
        title="10m wind speed (m/s) + direction",
        channel_decoder="vector",
        physical_quantity="speed (m/s)",
    ),
    "current": ProductSpec(
        grib_selectors={
            "u": {"parameterName": "u-component of current"},
            "v": {"parameterName": "v-component of current"},
        },
        title="Surface current speed (m/s) + direction",
        channel_decoder="vector",
        physical_quantity="speed (m/s)",
    ),
}


def stitch_tiles(zoom_dir: Path, zoom: int) -> np.ndarray:
    """Read every {zoom}/{x}/{y}.webp under zoom_dir into one (H, W, 4) array."""
    tile_count = 2**zoom
    pixels = TILE_SIZE * tile_count
    stitched = np.zeros((pixels, pixels, 4), dtype=np.uint8)
    for x in range(tile_count):
        col_dir = zoom_dir / str(x)
        if not col_dir.is_dir():
            raise FileNotFoundError(f"missing column dir: {col_dir}")
        for y in range(tile_count):
            tile_path = col_dir / f"{y}.webp"
            tile = np.asarray(Image.open(tile_path).convert("RGBA"))
            stitched[y * TILE_SIZE : (y + 1) * TILE_SIZE, x * TILE_SIZE : (x + 1) * TILE_SIZE] = tile
    return stitched


def decode_channels(stitched: np.ndarray, channels: list[dict]) -> dict[str, np.ndarray]:
    """Apply each channel's `min`/`max` to recover physical values; mask by alpha."""
    valid = stitched[..., 3] > 0
    out: dict[str, np.ndarray] = {"valid": valid}
    channel_index = {"R": 0, "G": 1, "B": 2}
    for ch in channels:
        idx = channel_index[ch["channel"]]
        raw = stitched[..., idx].astype(np.float32) / 255.0
        values = raw * (ch["max"] - ch["min"]) + ch["min"]
        values[~valid] = np.nan
        out[ch["id"]] = values
    return out


def mercator_pixel_to_latlon(y: np.ndarray, x: np.ndarray, map_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse Web Mercator pixel center -> (lat_deg, lon_deg)."""
    lon = (x / map_size) * 360.0 - 180.0
    merc_t = (0.5 - y / map_size) * (4.0 * math.pi)
    exp_t = np.exp(merc_t)
    sin_lat = (exp_t - 1.0) / (exp_t + 1.0)
    lat = np.degrees(np.arcsin(np.clip(sin_lat, -1.0, 1.0)))
    return lat, lon


def latlon_array_indices(lat: np.ndarray, lon: np.ndarray, grib_lats: np.ndarray, grib_lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbor indices into a regular lat/lon grid for query lat/lon points."""
    # grib_lats: 1-D sorted (either ascending or descending). Same for grib_lons.
    lat_ascending = grib_lats[0] < grib_lats[-1]
    if lat_ascending:
        lat_idx = np.searchsorted(grib_lats, lat).clip(0, len(grib_lats) - 1)
    else:
        lat_idx = (len(grib_lats) - 1 - np.searchsorted(grib_lats[::-1], lat)).clip(0, len(grib_lats) - 1)
    # Wrap longitude to [0, 360) if grib_lons is [0, 360); to [-180, 180) otherwise
    lon0, lon1 = grib_lons[0], grib_lons[-1]
    if lon0 >= 0 and lon1 > 180:  # 0..360
        lon = (lon + 360.0) % 360.0
    lon_idx = np.searchsorted(grib_lons, lon).clip(0, len(grib_lons) - 1)
    return lat_idx, lon_idx


def sample_grib_at_latlon(message: pygrib.gribmessage, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Sample a regular lat/lon GRIB message at the given lat/lon arrays (nearest neighbor)."""
    values = np.asarray(message.values, dtype=np.float32)
    if np.ma.isMaskedArray(message.values):
        values = np.where(message.values.mask, np.nan, values)
    glat, glon = message.latlons()
    lats_1d = glat[:, 0]
    lons_1d = glon[0, :]
    lat_idx, lon_idx = latlon_array_indices(lat, lon, lats_1d, lons_1d)
    return values[lat_idx, lon_idx]


def find_grib_message(grib_dir: Path, selector: dict[str, str]) -> pygrib.gribmessage:
    for grib_path in sorted(grib_dir.glob("*.grib2")):
        f = pygrib.open(str(grib_path))
        try:
            for n in range(1, int(f.messages) + 1):
                msg = f.message(n)
                if all(str(getattr(msg, k, "")) == v for k, v in selector.items()):
                    return msg
        finally:
            pass  # leave open; pygrib message holds a file handle
    raise RuntimeError(f"no message matched {selector} under {grib_dir}")


def reverse_project_to_latlon(
    decoded: dict[str, np.ndarray],
    target_shape: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Sample the Mercator-stitched arrays at each lat/lon cell of the target shape.

    This is the *inverse* of build_mercator_resample_plan, written independently
    so we don't reuse the pipeline's projection code.
    """
    ny, nx = target_shape
    map_size = decoded["valid"].shape[0]
    # Target lat/lon grid: assume the GRIB grid we compare against
    lats = np.linspace(90.0, -90.0, ny, dtype=np.float32)  # north -> south
    lons = np.linspace(0.0, 360.0 - 360.0 / nx, nx, dtype=np.float32)
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    # Forward project lat/lon -> Mercator pixel (matches latlon_to_pixel_xy in tiles.py)
    lon_wrapped = ((lon_grid + 180.0) % 360.0) - 180.0
    lat_clamped = np.clip(lat_grid, -85.05112878, 85.05112878)
    sin_lat = np.sin(np.deg2rad(lat_clamped))
    px_x = ((lon_wrapped + 180.0) / 360.0) * map_size
    px_y = (0.5 - np.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * np.pi)) * map_size
    xi = np.clip(np.floor(px_x).astype(np.int64), 0, map_size - 1)
    yi = np.clip(np.floor(px_y).astype(np.int64), 0, map_size - 1)
    sampled = {}
    for key, arr in decoded.items():
        if key == "valid":
            sampled[key] = arr[yi, xi]
        else:
            sampled[key] = arr[yi, xi]
    return sampled


def physical_arrays_from_grib(spec: ProductSpec, grib_dir: Path) -> dict[str, np.ndarray]:
    """Read fresh physical values from GRIB and return per-product canonical fields."""
    messages = {key: find_grib_message(grib_dir, sel) for key, sel in spec.grib_selectors.items()}
    arrays = {}
    for key, msg in messages.items():
        v = np.asarray(msg.values, dtype=np.float32)
        if np.ma.isMaskedArray(msg.values):
            v = np.where(msg.values.mask, np.nan, v)
        arrays[key] = v
    shape = next(iter(arrays.values())).shape
    if spec.channel_decoder == "wave":
        mwd = arrays["mwd"]
        swh = arrays["swh"]
        theta = np.deg2rad(mwd + 180.0)
        east = np.sin(theta)
        north = np.cos(theta)
        return {"east": east, "north": north, "height": swh, "shape": shape}
    else:
        u = arrays["u"]
        v = arrays["v"]
        speed = np.sqrt(u * u + v * v)
        # Normalize to unit vector for direction arrows
        with np.errstate(invalid="ignore", divide="ignore"):
            east = np.where(speed > 0, u / speed, 0.0)
            north = np.where(speed > 0, v / speed, 0.0)
        return {"east": east, "north": north, "speed": speed, "u": u, "v": v, "shape": shape}


def physical_arrays_from_tiles(spec: ProductSpec, decoded: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map RGBA-decoded channels back to canonical (east, north, magnitude)."""
    if spec.channel_decoder == "wave":
        # wave channels: R=wave_east in [-1,1], G=wave_north in [-1,1], B=wave_height
        return {
            "east": decoded["wave_east"],
            "north": decoded["wave_north"],
            "height": decoded["wave_height"],
            "valid": decoded["valid"],
        }
    # vector products: R/G are unit-vector east/north, B is speed magnitude.
    # (Earlier encoding stored R/G as raw u/v; switched to unit vectors so the
    # direction quantization grid is constant regardless of speed.)
    keys = [k for k in decoded.keys() if k != "valid"]
    east = decoded[keys[0]]
    north = decoded[keys[1]]
    speed = decoded[keys[2]]
    u = east * speed
    v = north * speed
    return {"east": east, "north": north, "speed": speed, "u": u, "v": v, "valid": decoded["valid"]}


def style_axes(ax, title: str, extent: tuple[float, float, float, float]):
    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])


def render_product(
    spec: ProductSpec,
    tile_fields: dict[str, np.ndarray],
    ref_fields: dict[str, np.ndarray],
    out_path: Path,
    hour: str,
    product: str,
):
    """3-panel figure: stitched (in lat/lon), reference, diff of magnitude."""
    # Reproject the Mercator stitched fields to the GRIB's lat/lon shape
    target_shape = ref_fields["shape"]
    reproj = reverse_project_to_latlon(
        {k: v for k, v in tile_fields.items() if k != "valid"} | {"valid": tile_fields.get("valid", np.ones(tile_fields["east"].shape, dtype=bool))},
        target_shape,
    )
    valid_reproj = reproj.pop("valid")

    # Pick the magnitude field per product
    if spec.channel_decoder == "wave":
        ref_mag = ref_fields["height"]
        til_mag = reproj["height"]
    else:
        ref_mag = ref_fields["speed"]
        til_mag = reproj["speed"]
    # Mask tile mag where invalid
    til_mag = np.where(valid_reproj, til_mag, np.nan)

    # Set up extents (full globe)
    extent = (-180.0, 180.0, -90.0, 90.0)
    # The arrays are oriented north->south, so we flip for imshow
    ref_mag_disp = ref_mag
    til_mag_disp = til_mag

    fig, axes = plt.subplots(1, 3, figsize=(24, 6))
    vmin = float(np.nanmin(ref_mag_disp)) if np.isfinite(ref_mag_disp).any() else 0.0
    vmax = float(np.nanmax(ref_mag_disp)) if np.isfinite(ref_mag_disp).any() else 1.0

    # Panel 1: stitched (decoded) magnitude
    im0 = axes[0].imshow(til_mag_disp, extent=extent, origin="upper", vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
    plt.colorbar(im0, ax=axes[0], label=spec.physical_quantity)
    style_axes(axes[0], f"Pipeline tiles ({hour}, {product})", extent)
    add_quiver(axes[0], reproj.get("east"), reproj.get("north"), valid_reproj, extent)

    # Panel 2: reference (pygrib) magnitude
    im1 = axes[1].imshow(ref_mag_disp, extent=extent, origin="upper", vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
    plt.colorbar(im1, ax=axes[1], label=spec.physical_quantity)
    style_axes(axes[1], f"GRIB reference ({hour}, {product})", extent)
    add_quiver(axes[1], ref_fields["east"], ref_fields["north"], np.isfinite(ref_mag), extent)

    # Panel 3: diff over the intersection of valid regions only. Otherwise the
    # mask-bleed in the tile reproj inflates the stats by comparing
    # tile-value-vs-NaN cells.
    both_valid = np.isfinite(ref_mag_disp) & np.isfinite(til_mag_disp) & valid_reproj
    diff = np.where(both_valid, til_mag_disp - ref_mag_disp, np.nan)
    finite_diff = diff[np.isfinite(diff)]
    if finite_diff.size:
        dmax = max(0.01, float(np.nanpercentile(np.abs(finite_diff), 99)))
    else:
        dmax = 1.0
    im2 = axes[2].imshow(diff, extent=extent, origin="upper", vmin=-dmax, vmax=dmax, cmap="RdBu_r", aspect="auto")
    plt.colorbar(im2, ax=axes[2], label=f"diff ({spec.physical_quantity})")
    style_axes(axes[2], f"Diff (tiles - reference), max |x| p99={dmax:.3f}", extent)

    fig.suptitle(spec.title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)

    # Numerical summary.
    # Mean-abs is the most honest single number for "average per-pixel error".
    # p99 is dominated by gradient cells (storm edges) where 1px nearest-neighbor
    # offsets in the comparison produce large diffs even when the data is right.
    if finite_diff.size:
        ref_p99 = float(np.nanpercentile(np.abs(ref_mag), 99))
        # Tight tolerance: 2x quantization step
        channel_range_for_mag = ref_p99
        quant_step = channel_range_for_mag / 255.0
        within_tight = float(np.mean(np.abs(finite_diff) < 2 * quant_step))
        within_loose = float(np.mean(np.abs(finite_diff) < 0.05 * ref_p99))
        return {
            "n_finite_ref": int(np.isfinite(ref_mag).sum()),
            "n_finite_tile_reproj": int(np.isfinite(til_mag).sum()),
            "n_intersection": int(both_valid.sum()),
            "diff_mean_abs": float(np.mean(np.abs(finite_diff))),
            "diff_p50_abs": float(np.median(np.abs(finite_diff))),
            "diff_p99_abs": float(np.percentile(np.abs(finite_diff), 99)),
            "diff_max_abs": float(np.max(np.abs(finite_diff))),
            "ref_p99_abs": ref_p99,
            "diff_mean_rel": float(np.mean(np.abs(finite_diff)) / max(ref_p99, 1e-6)),
            "pct_within_2x_quant_step": within_tight,
            "pct_within_5pct_of_ref": within_loose,
        }
    return {"n_finite_ref": 0, "n_finite_tile_reproj": 0, "n_intersection": 0}


def add_quiver(ax, east: np.ndarray | None, north: np.ndarray | None, valid: np.ndarray, extent):
    if east is None or north is None:
        return
    ny, nx = east.shape
    # Subsample to ~40 arrows across
    step_y = max(1, ny // 40)
    step_x = max(1, nx // 80)
    ys = np.linspace(extent[3], extent[2], ny)
    xs = np.linspace(extent[0], extent[1], nx)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    mask = valid & np.isfinite(east) & np.isfinite(north)
    eu = np.where(mask, east, np.nan)[::step_y, ::step_x]
    nv = np.where(mask, north, np.nan)[::step_y, ::step_x]
    yq = yy[::step_y, ::step_x]
    xq = xx[::step_y, ::step_x]
    ax.quiver(xq, yq, eu, nv, color="white", scale=40, width=0.0015, alpha=0.7)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles-root", type=Path, required=True)
    p.add_argument("--grib-dir", type=Path, required=True, help="Directory of source .grib2 files for this hour")
    p.add_argument("--hour", required=True)
    p.add_argument("--product", choices=list(PRODUCT_SPECS), required=True)
    p.add_argument("--zoom", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    spec = PRODUCT_SPECS[args.product]
    product_root = args.tiles_root / args.product / args.hour
    metadata = json.loads((product_root / "metadata.json").read_text())
    if "channels" not in metadata:
        raise RuntimeError(f"metadata.json missing 'channels' field at {product_root}")
    zoom_dir = product_root / str(args.zoom)
    if not zoom_dir.is_dir():
        raise FileNotFoundError(f"no tiles at zoom {args.zoom}: {zoom_dir}")

    print(f"stitching {args.product} {args.hour} z={args.zoom} from {zoom_dir}")
    stitched = stitch_tiles(zoom_dir, args.zoom)
    decoded = decode_channels(stitched, metadata["channels"])
    tile_fields = physical_arrays_from_tiles(spec, decoded)

    print(f"reading reference from {args.grib_dir}")
    ref_fields = physical_arrays_from_grib(spec, args.grib_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{args.product}_{args.hour}_z{args.zoom}.png"
    print(f"rendering -> {out_path}")
    stats = render_product(spec, tile_fields, ref_fields, out_path, args.hour, args.product)

    summary_path = args.output_dir / f"{args.product}_{args.hour}_z{args.zoom}.json"
    summary_path.write_text(json.dumps(stats, indent=2))
    print(f"diff stats: {stats}")


if __name__ == "__main__":
    main()
