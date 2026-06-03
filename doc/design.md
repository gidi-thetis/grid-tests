# Low-Level GRIB Extractor Design

This document designs a dedicated, hardware-aware extractor for the small set of layers we need for animated data tiles:

- Waves: `mwd`, `swh`
- Wind: `10u`, `10v`
- Currents: `u-component of current`, `v-component of current`

The goal is not a generic GRIB library. The goal is a fast extraction path for this exact Spire GRIB2 layout on Apple Silicon.

## Design Goals

- Open each GRIB file once.
- Avoid repeated file scans.
- Decode only the selected messages.
- Use memory mapping for GRIB input files.
- Minimize copies between decode, scale, projection, and packing.
- Reuse bitmap expansion plans for ocean layers.
- Use Apple Silicon efficiently:
  - CPU performance cores for JPEG2000/GRIB decode.
  - Torch MPS or Metal kernels for scale, bitmap scatter, vector math, projection, and packing.
  - Apple ImageIO only when it preserves numeric precision and passes validation.

## Important Constraint

GRIB unpacking has two separate parts:

1. JPEG2000 decompression of packed samples.
2. GRIB-specific reconstruction:
   - reference value
   - binary scale factor
   - decimal scale factor
   - optional bitmap expansion
   - missing values
   - grid orientation

Apple ImageIO/CoreGraphics can decode some JPEG2000 codestreams, but in our test it returned `8-bit` display grayscale for a `13-bit` wind field and failed on bitmap ocean streams. Therefore ImageIO cannot currently be the canonical scientific decoder.

The canonical path should use OpenJPEG/ecCodes-compatible decoding for correctness. In the current prototype, `imagecodecs` provides an optimized native JPEG2000 backend that successfully decodes the raw GRIB Section 7 codestreams at full bit depth, including bitmap ocean streams.

ImageIO should remain disabled. It decoded some full-grid fields, but returned 8-bit display grayscale and failed bitmap ocean streams.

## Layer Storage Classes

### Full-Grid Layers

Examples:

- `10u`
- `10v`

Storage:

- Section 7 contains a `2880 x 1441` JPEG2000 codestream.
- No bitmap.
- One decoded sample per grid cell.

Decode path:

```text
mmap GRIB file
  -> locate selected message
  -> section 7 JPEG2000 codestream
  -> decode to packed integer buffer
  -> apply GRIB scaling on MPS/Metal/Torch
  -> float32 full grid
```

### Bitmap Ocean Layers

Examples:

- `mwd`
- `swh`
- current `u`
- current `v`

Storage:

- Section 6 contains a bitmap.
- Section 7 contains a `N x 1` JPEG2000 codestream of valid ocean samples only.
- The stream must be expanded back to the full `2880 x 1441` grid.

Decode path:

```text
mmap GRIB file
  -> locate selected message
  -> section 6 bitmap
  -> section 7 JPEG2000 codestream
  -> decode valid-ocean sample stream
  -> apply GRIB scaling on MPS/Metal/Torch
  -> scatter valid samples into full grid using precomputed bitmap indices
  -> missing cells become NaN
  -> float32 full grid
```

## Proposed Library Shape

Recommended implementation language: C++/Objective-C++ core with a Python binding.

Why:

- Direct access to `mmap`.
- Direct ecCodes/OpenJPEG C APIs.
- Optional direct Apple ImageIO/CoreGraphics experiments.
- Explicit ownership of aligned buffers.
- Python can continue orchestrating projection/tile experiments.

Suggested package layout:

```text
fastgrib/
  include/
    fastgrib.h
  src/
    grib_index.cc
    section_parser.cc
    openjpeg_decoder.cc
    imageio_decoder.mm
    bitmap_expand.cc
    scale_kernels.mm
    pybind_module.cc
  python/
    fastgrib/__init__.py
```

## Runtime Architecture

### 1. Indexer

Build an index once per forecast hour.

Responsibilities:

- Memory-map each GRIB bundle.
- Walk GRIB messages.
- Record message offsets and section offsets.
- Record section 6 bitmap offset/length.
- Record section 7 codestream offset/length.
- Record scale metadata:
  - `referenceValue`
  - `binaryScaleFactor`
  - `decimalScaleFactor`
  - `bitsPerValue`
- Record grid metadata:
  - `Ni`
  - `Nj`
  - bitmap present
  - value count
- Match only the six desired layers.

Output:

```text
LayerHandle {
  source_file_fd
  message_offset
  section6_offset
  section6_length
  section7_offset
  section7_length
  ni
  nj
  value_count
  bitmap_present
  scale_metadata
}
```

This avoids repeated `pygrib.open()` and message scanning.

### 2. Decode Scheduler

Decode selected layers in parallel.

Recommended default:

- One worker per needed layer for one hour: `6` workers.
- Bound total workers when running multiple hours.
- Keep each worker independent because JPEG2000 decode is CPU-bound.

Scheduling strategy:

```text
for hour:
  index all bundles
  submit six layer decode tasks
  wait for decoded buffers
  pass buffers to GPU projection/packing
```

### 3. JPEG2000 Decoder

Canonical decoder:

- `imagecodecs.jpeg2k_decode` for the current Python/native prototype.
- Later, direct OpenJPEG C API if we want to remove the Python package dependency.
- ecCodes C API remains the safest fallback if a future packing template is not handled by `imagecodecs`.

Validated so far:

- Full-grid wind fields decode as full-resolution integer arrays.
- Bitmap ocean fields decode as `1 x N` valid-sample streams.
- After native scale metadata and Torch/MPS scale/scatter, values match pygrib with zero error for five of six tested layers and `3.05e-05` max error for `mwd`.

Decoder interface:

```cpp
DecodedSamples decode_jpeg2000(const uint8_t* codestream, size_t length);
```

For full-grid fields:

- returns `ni * nj` samples.

For bitmap fields:

- returns `numberOfValues` valid samples.

### 4. Scale And Bitmap Expansion

Scaling formula:

```text
physical_value = (referenceValue + coded_sample * 2^binaryScaleFactor) / 10^decimalScaleFactor
```

GPU path:

- Upload decoded integer/float sample buffer to MPS/Torch/Metal.
- Apply scale in a single vector operation.
- For bitmap fields:
  - Precompute `valid_indices` from Section 6 bitmap once per bitmap pattern.
  - Allocate full-grid float32 output.
  - Fill with NaN.
  - Scatter scaled samples into `valid_indices`.

The bitmap index is reusable across many ocean layers because most maritime layers share the same ocean mask.

### 5. Buffer Ownership And Copy Minimization

Ideal buffer flow:

```text
mmap GRIB bytes
  -> decoder writes into aligned native buffer
  -> expose native buffer to Python as NumPy without copy
  -> torch.from_numpy(...) creates CPU tensor view
  -> one transfer to MPS for scale/project/pack
```

Alternative lower-copy future:

```text
mmap GRIB bytes
  -> decoder writes into Metal shared buffer
  -> Metal/Torch consumes shared buffer
```

The second path is harder because OpenJPEG decodes on CPU and expects CPU memory. On Apple Silicon unified memory helps, but PyTorch MPS does not generally let us hand it arbitrary Metal buffers as tensors. The practical first version should use NumPy zero-copy views over native buffers, then one explicit transfer to MPS.

## Product Pipeline

After extraction, the Python side can keep the optimized tile logic:

```text
fastgrib.extract(hour, layers)
  -> six float32 arrays
  -> project all six arrays once on MPS
  -> pack RGBA on MPS
  -> submit WebP tile writes
```

Current best Python demo pieces to preserve:

- Parallel decode/cache idea: `combined_full_pipeline_demo.py`
- Project-once structure: `combined_project_once_demo.py`
- Torch packing and batched tile submit: `combined_torch_pack_batched_tiles_demo.py`

## ImageIO Fast Path

ImageIO path should be behind a strict validation gate.

Only try it when:

- `bitmapPresent == 0`
- JPEG2000 codestream is full `2880 x 1441`
- `CGImage` exposes sufficient bit depth
- decoded samples match ecCodes/OpenJPEG within exact or acceptable tolerance

Current status:

- Tested on `10u`.
- ImageIO returned `8-bit` grayscale for a `13-bit` GRIB field.
- Not acceptable for canonical data extraction.

Decision:

- Do not use ImageIO for production extraction yet.
- Keep `imageio_decoder.mm` optional/experimental.

## Validation Plan

Before using the low-level extractor in tile generation:

1. Pick representative layers:
   - `10u`
   - `10v`
   - `mwd`
   - `swh`
   - current `u`
   - current `v`
2. Decode with pygrib/ecCodes reference path.
3. Decode with low-level extractor.
4. Compare:
   - shape
   - finite/missing count
   - min/max
   - max absolute error
   - mean absolute error
   - random sample equality
5. Only enable a fast path if it passes.

## Expected Performance Wins

Likely wins:

- Avoid repeated Python GRIB scanning.
- Avoid repeated `pygrib` object setup.
- Decode selected layers concurrently.
- Reuse bitmap index expansion plans.
- Move scale/scatter math to MPS/Metal.

Uncertain wins:

- Replacing ecCodes JPEG2000 decode with direct OpenJPEG.
- Apple ImageIO decoding.
- Fully zero-copy GPU ingestion.

Known bottleneck after warm cache:

- WebP tile writing/submission is currently the largest warm-path cost.
- Low-level GRIB extraction mostly improves the cold path.

## Implementation Phases

### Phase 1: Low-Level Indexer Prototype

Build a small Python extension or standalone C++ tool that:

- mmaps a GRIB file
- walks messages and sections
- prints selected layer offsets and metadata
- does not decode values yet

Success criteria:

- Finds the same six layers as Python.
- Matches section 6 and section 7 offsets/lengths from `grib_layer_analysis.json`.

### Phase 2: Canonical Decode Binding

Use `imagecodecs.jpeg2k_decode` initially to decode selected Section 7 payloads.

Success criteria:

- Produces arrays matching pygrib for all six layers.
- Handles both full-grid and bitmap layers.

Current status:

- Implemented in `fastgrib_decode_demo.py`.
- Five-hour six-layer unpack timing: `12.05s`.
- Validation against pygrib passed.

### Phase 3: MPS/Torch Scaling And Bitmap Expansion

Move scale and bitmap expansion out of pygrib into vectorized MPS/Torch operations.

Success criteria:

- Same numeric output as pygrib.
- Faster than `message.values` for bitmap layers.

### Phase 4: Integrated Tile Demo

Create a new demo that replaces Python GRIB decode with `fastgrib.extract()`, then reuses:

- project-once
- Torch RGBA packing
- batched tile submit

Success criteria:

- Cold five-hour pipeline beats current `120.73s`.
- Warm path remains close to `31.78s` or better.

### Phase 5: Optional ImageIO Experiment

Only after canonical extraction works:

- Revisit ImageIO for full-grid wind fields.
- Search for a way to preserve 12-24 bit samples.
- Keep disabled unless validated.

## Recommended Next Step

Start with Phase 1: a low-level indexer prototype.

Do not start by replacing JPEG2000 decode. First prove we can parse exactly the six target messages, locate Section 6/7, and produce stable layer handles with no pygrib dependency in the hot path.
