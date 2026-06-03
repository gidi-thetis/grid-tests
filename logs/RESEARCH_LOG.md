# GRIB Tile Pipeline Research Log

This file is the running summary of the GRIB-to-data-tile research. Update it after each experiment so we can keep the small demo scripts separate and later cherry-pick the best-performing pieces.

## Current Goal

Generate compact WebP data tiles for client-side animation of waves, wind, and currents from cached Spire GRIB2 forecast hours.

Current animation products:

- Waves: `mwd` + `swh`
- Wind: `10u` + `10v`
- Currents: `u-component of current` + `v-component of current`

Each product writes RGBA uint8 data tiles for zooms `2,3,4`:

- `R`: east/vector component
- `G`: north/vector component
- `B`: intensity, such as height or speed
- `A`: valid-data mask

## Milestones

### 1. Baseline Visual Tile Pipeline

Started from a Python GRIB processing script that decoded GRIB layers, projected them to Web Mercator, and wrote map tiles.

What we learned:

- GRIB decode and tile writing were the dominant early costs.
- Multiprocessing and shared memory were needed because large arrays were expensive to pickle/copy.
- Projection/raster operations could use Torch/MPS effectively after the GRIB values were decoded.

### 2. Multi-Layer And Multi-Hour Generation

Extended the pipeline to process multiple GRIB bundles per forecast hour and multiple forecast hours from the local cache.

What we achieved:

- Deduplicated repeated layers across bundles.
- Generated multiple zoom levels from one max-resolution raster.
- Built `process_hours.py` for multi-hour experiments.
- Found that too much hour-level parallelism caused contention; per-hour internal workers were more useful.

### 3. Shift From Visual Tiles To Data Tiles

Created data-tile pipelines instead of color-rendered map tiles.

Important files:

- `pack_data_tiles.py`
- `pack_data_forecast.py`
- `pack_wave_front_forecast.py`

What changed:

- Packed physical values into RGBA channels.
- Let the client handle rendering/animation.
- Generated metadata with decode ranges.
- This made the tiles useful for animated wave/current/wind visualization, not just static maps.

### 4. Wave Front Product

Built a wave-front product using:

- `mwd`: mean wave direction
- `swh`: significant wave height
- Later: `mwp` was explored but removed from the compact sin/cos product.

Initial encoding used raw direction degrees, then moved to sin/cos vector encoding.

Why:

- Raw `0..360` direction has discontinuity artifacts.
- Lossy WebP and interpolation can corrupt circular values near `0/360`.
- Storing direction as vector components is safer.

Final wave product:

- `R = east propagation component`
- `G = north propagation component`
- `B = wave height`
- `A = valid mask`

Important file:

- `pack_wave_sincos_forecast.py`

Measured five-hour q70 result:

- Total generation: about `9.93s`
- Tile payload: about `5.90 MiB`
- `1680` tiles for five hours

### 5. Wind And Current Products

Added generic vector products in:

- `pack_vector_forecast.py`

Wind:

- `10u`
- `10v`
- `B = sqrt(u^2 + v^2)`

Currents:

- `u-component of current`
- `v-component of current`
- `B = sqrt(u^2 + v^2)`

Measured five-hour q70 result:

- Wind: `8.73s`, `2.63 MiB`
- Currents: `17.17s`, `4.10 MiB`

### 6. Local Viewer

Built `wave_tile_viewer.html` as a small local Leaflet + Canvas viewer.

What it does:

- Loads OpenStreetMap base map.
- Switches between Waves, Wind, and Currents.
- Fetches data tiles and decodes RGBA values client-side.
- Renders Windy-like animated particles/crests.

Viewer improvements:

- Fixed Leaflet sizing/alignment.
- Switched particle motion to screen-pixel speed so zoom levels preserve visible animation speed.
- Added product-specific styles.
- Muted colors.
- Added particle lifecycle: fade in, move briefly, fade out.

### 7. Compression Experiments

Compared lossy WebP q70 with lossless WebP.

Five-hour tile payloads:

- Waves q70: `5.90 MiB`
- Waves lossless: `68.05 MiB`
- Wind q70: `2.63 MiB`
- Wind lossless: `75.02 MiB`
- Currents q70: `4.10 MiB`
- Currents lossless: `50.52 MiB`

What we learned:

- WebP creation time is only about `4.4%` to `10%` of total time.
- Lossless is sometimes similar in encode time, but much larger in bytes.
- q70 is the better default for poor internet conditions.

### 8. GRIB Layer Storage Analysis

Created:

- `grib_layer_analysis.json`
- Canvas report: `grib-layer-storage-analysis.canvas.tsx`

Findings:

- All `42` layers in the cached hour use `packingType=grid_jpeg`.
- GRIB Section 7 contains a JPEG2000 codestream.
- `26` layers are full `2880 x 1441` JPEG2000 grids.
- `16` ocean/maritime layers are bitmap-backed `N x 1` JPEG2000 streams that must be expanded through GRIB Section 6 bitmap.

Decode paths:

- Full-grid layers: JPEG2000 decode full grid, then apply GRIB scaling.
- Bitmap ocean layers: JPEG2000 decode valid-ocean stream, apply GRIB scaling, scatter into full grid using bitmap, missing cells become NaN.

Apple ImageIO/CoreGraphics experiment:

- Could decode some full-grid codestreams.
- Returned 8-bit display grayscale, not full scientific precision.
- Failed on bitmap ocean streams.
- Not safe for the canonical scientific tile pipeline.

### 9. Decode Cache Demo

Created:

- `combined_decode_cache_demo.py`

Purpose:

- Decode six needed layers per hour into `.npy` files.
- Reuse decoded arrays across experiments.

Results:

- One-hour cold cache: `55.72s`
- One-hour warm cache: `1.13s`
- Five-hour cold cache: `305.95s`
- Five-hour warm cache: `4.88s`

What we learned:

- `.npy` cache is very effective once populated.
- Cold sequential decode is too slow.
- Need process-level parallel GRIB decode.

### 10. Decode Method Benchmark

Created:

- `decode_method_benchmark.py`

Compared:

- `message.values`
- `message.codedValues`
- reshape-only full-grid path

Representative `f000` findings:

- `codedValues` is not consistently faster than `message.values`.
- Bitmap layers cannot be reshaped directly because coded stream length is smaller than the full grid.
- Current layers are the most expensive decode bottleneck.

### 11. Parallel Decode Benchmark

Created:

- `parallel_decode_benchmark.py`

For one hour, six product layers:

- `1` worker: `50.00s`
- `2` workers: `42.69s`
- `3` workers: `28.74s`
- `6` workers: `18.11s`

What we achieved:

- Process-level parallelism gives a real speedup.
- It is not linear, but six workers reduced one-hour decode by about `2.76x`.

### 12. Combined Full Pipeline Demo

Created:

- `combined_full_pipeline_demo.py`

Pipeline:

- Scan all needed layers once.
- Decode/cache six arrays with parallel workers.
- Generate waves, wind, and currents in one script.

Five-hour results:

- Cold cache: `104.30s`
- Warm cache: `56.97s`

What we learned:

- Parallel decode + cache works.
- Warm path was still slow because it projected each product separately.

### 13. Project-Once Demo

Created:

- `combined_project_once_demo.py`

Pipeline:

- Decode/cache six arrays.
- Project all six arrays in one shared pass.
- Pack each product from projected arrays.

Five-hour results:

- Cold cache: `142.03s`
- Warm cache: `56.02s`

What we learned:

- Shared projection itself is fast.
- Projection was not the main warm bottleneck.
- Warm bottlenecks became pack RGBA and tile writing.

### 14. Torch Pack + Batched Tile Submit Demo

Created:

- `combined_torch_pack_batched_tiles_demo.py`

Pipeline:

- Decode/cache six arrays.
- Project all six arrays once and keep projected grids on Torch/MPS.
- Pack RGBA on Torch.
- Submit all product/zoom tile writes before waiting for completion.

Five-hour warm-cache results:

- Total: `31.78s`
- Scan: `4.53s`
- Cache validation: `0.53s`
- Array load: `0.30s`
- Project all layers: `2.13s`
- Torch pack RGBA: `1.96s`
- Tile submit/write: `20.01s`
- Finish tile futures: `1.03s`

Five-hour cold-cache results:

- Total: `120.73s`
- Decode: `86.92s`
- Project all layers: `1.76s`
- Torch pack RGBA: `1.78s`
- Tile submit/write: `22.68s`

What we achieved:

- Warm path improved from `56.02s` to `31.78s`.
- Pack stage improved from about `22.25s` to `1.96s`.
- The main remaining warm bottleneck is tile writing/submission.

### 15. Native Index + Imagecodecs Unpack Demo

Created:

- `setup.py`
- `fastgrib_native.cpp`
- `fastgrib_index_demo.py`
- `fastgrib_decode_demo.py`

What changed:

- Added a native C++/pybind11 extension for mmap-based GRIB2 indexing.
- The native indexer parses GRIB sections directly and finds only the six target layers.
- It records Section 6 bitmap offsets, Section 7 JPEG2000 payload offsets, grid shape, scale metadata, and bitmap presence.
- Added native bitmap valid-index extraction.
- Added `imagecodecs` as an optimized JPEG2000 decode backend.
- Used Torch/MPS for GRIB scale application and bitmap scatter expansion.

Native index benchmark for five hours:

- pygrib scan total: about `0.54s`
- native mmap scan total: about `0.007s`
- bitmap valid-index extraction: about `0.052s`
- IDs matched exactly.

Fast decode validation for `f000`:

- `wave_mwd`: max absolute error `3.05e-05`
- `wave_swh`: max absolute error `0`
- `wind_10u`: max absolute error `0`
- `wind_10v`: max absolute error `0`
- `current_u`: max absolute error `0`
- `current_v`: max absolute error `0`

Fast decode timing for one hour, six layers:

- `wave_mwd`: about `0.36s`
- `wave_swh`: about `0.11s`
- `wind_10u`: about `0.19s`
- `wind_10v`: about `0.19s`
- `current_u`: about `0.45s`
- `current_v`: about `0.47s`

Five-hour fast decode timing:

- All six layers for `f000-f004`: `12.05s`

What we achieved:

- This is the first successful optimized unpacking path that avoids pygrib value extraction.
- It preserves numeric correctness against pygrib.
- It handles both full-grid fields and bitmap ocean fields.
- It is dramatically faster than previous pygrib cold decode paths.

Important correction to earlier design:

- Apple ImageIO was not suitable.
- `imagecodecs` works for raw JPEG2000 codestreams and preserves full bit depth.

### 16. Integrated FastGRIB Full Pipeline Demo

Created:

- `combined_fastgrib_pipeline_demo.py`

Pipeline:

- Native mmap GRIB index via `fastgrib_native`.
- Raw Section 7 JPEG2000 decode via `imagecodecs`.
- GRIB scaling and bitmap expansion via Torch/MPS.
- Project all six layers once.
- Pack all three RGBA products on Torch/MPS.
- Submit batched q70 WebP tile writes.

Five-hour result for `f000-f004`, all three products:

- Total: `13.01s`
- Decode/unpack: `9.42s`
- Project all layers: `0.44s`
- Pack RGBA: `0.71s`
- Tile submit/write: `2.29s`
- Finish tile futures: `0.04s`

Output:

- `combined_fastgrib_pipeline_tiles`
- Waves: `5.88 MiB`, `1680` tiles
- Wind: `3.82 MiB`, `1680` tiles
- Currents: `4.10 MiB`, `1680` tiles

What we achieved:

- This is the first complete fast cold pipeline without decoded `.npy` cache.
- It is faster than every previous cold and warm combined demo.
- It makes decoded-array caching optional rather than required for good performance.
- The remaining primary bottleneck is now JPEG2000 decode itself.

### 17. Cross-Platform Package And Docker Smoke Test

Created:

- `fastgrib_tiles/`
- `pyproject.toml`
- `setup.py`
- `MANIFEST.in`
- `Dockerfile.fastgrib-test`
- `.dockerignore`
- `FASTGRIB_PACKAGE_README.md`

Package:

- Name: `fastgrib-tiles`
- Native extension: `fastgrib_native`
- CLI: `fastgrib-smoke`

What it includes:

- Native mmap/file-mapping GRIB indexer.
- Cross-platform C++ mapping support:
  - POSIX mmap on macOS/Linux.
  - Win32 file mapping on Windows.
- JPEG2000 decode through `imagecodecs`.
- Torch-based scale and bitmap expansion.
- Python API:
  - `native_scan_hour(...)`
  - `decode_layer(...)`
  - `decode_hour(...)`

Validation:

- Local editable install succeeded.
- Local CLI smoke test on `f000` CPU: `1.755s`.
- Docker CPU image build succeeded.
- Docker smoke test against mounted GRIB cache: `1.962s`.

Packaging note:

- Docker uses CPU-only Torch from the PyTorch CPU index to avoid pulling a large CUDA dependency stack.

## Current Best Findings

Best complete pipeline demo:

- `combined_fastgrib_pipeline_demo.py`
- Five hours, three products: `13.01s`

Previous best warm-cache generation demo:

- `combined_torch_pack_batched_tiles_demo.py`
- Five hours, three products: `31.78s`

Best research demo for GRIB unpacking:

- `fastgrib_decode_demo.py`
- Five hours, six layers: `12.05s`

Best current data representation:

- q70 lossy WebP RGBA uint8 data tiles.
- Direction stored as vector components.
- Cache decoded float32 layers if GRIBs are reused.

Main remaining bottlenecks:

- Cold path: JPEG2000 decode through `imagecodecs`.
- Warm path: optional now; full cold pipeline is already faster than previous warm-cache demos.

## Next Experiments

0. Low-level GRIB extractor design:
   - Design doc: `LOW_LEVEL_GRIB_EXTRACTOR_DESIGN.md`
   - Goal: dedicated extractor for the six needed layers.
   - Canonical path should use mmap + direct section indexing + OpenJPEG/ecCodes-compatible decode + Torch/MPS scale/scatter.
   - Apple ImageIO remains experimental only because it returned 8-bit display data for a 13-bit field and failed bitmap ocean streams.

1. Optimize tile writing:
   - Try fewer tile worker processes.
   - Try persistent shared memory per product/hour.
   - Try writing larger batched tile jobs per process.
   - Compare WebP method/quality settings for speed/size.

2. Optimize scan/cache validation:
   - Cache layer references per forecast hour.
   - Avoid rescanning all GRIB files when source metadata has not changed.

3. Optimize cold decode:
   - Test decode worker counts per machine.
   - Decode multiple hours concurrently with bounded workers.
   - Investigate direct ecCodes C/Python API for selected message extraction.

4. Decide which demo pieces to merge:
   - Parallel decode cache from `combined_full_pipeline_demo.py`.
   - Project-once structure from `combined_project_once_demo.py`.
   - Torch packing and batched tile submit from `combined_torch_pack_batched_tiles_demo.py`.
