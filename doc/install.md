# Installing and building fastgrib-tiles

## Requirements

- Python 3.10+
- C++17 compiler (Xcode CLI tools on macOS, `build-essential` on Debian/Ubuntu)
- [pybind11](https://github.com/pybind/pybind11) (pulled in at build time via `pyproject.toml`)

Runtime dependencies (installed automatically):

- `numpy`, `Pillow`, `torch`, `imagecodecs`

Optional:

- `pygrib` — validation and legacy benchmarks (`pip install -e ".[validation]"`)

## Local editable install

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install -e ".[validation]"
```

This compiles the `fastgrib_native` extension from `src/fastgrib_tiles/native/fastgrib_native.cpp` and installs the `fastgrib_tiles` package from `src/`.

Verify:

```bash
fastgrib-smoke --base-cache-dir s3_downloads/2026-06-02_00_00_00 --hours f000 --summaries
python -c "from fastgrib_tiles import decode_hour; print('ok')"
```

## Rebuild after C++ changes

```bash
pip install -e . --force-reinstall --no-deps
```

Or remove build artifacts and reinstall:

```bash
rm -rf build *.egg-info src/*.so
pip install -e .
```

## Running the fast pipeline (CLI)

After install, the main entry point is **`fastgrib-tiles`**:

```bash
fastgrib-tiles --help

fastgrib-tiles \
  --base-cache-dir s3_downloads/2026-06-02_00_00_00 \
  --output output/combined_fastgrib_pipeline_tiles \
  --hours f000,f001,f002,f003,f004 \
  --device mps \
  --tile-workers 12
```

Equivalent: `fastgrib tiles …` (subcommand). Decode-only check: `fastgrib-smoke` or `fastgrib smoke …`.

## Running scripts

Scripts expect the package to be installed (editable install above). Run from the repo root:

```bash
# Same pipeline via thin wrapper
python scripts/demos/combined_fastgrib_pipeline_demo.py

# Pack wave tiles only
python -m fastgrib_tiles.packing.wave

# Pack wind or current vector tiles
VECTOR_PRODUCT=wind python -m fastgrib_tiles.packing.vector
```

Environment variables commonly used:

| Variable | Default | Purpose |
|----------|---------|---------|
| `BASE_CACHE_DIR` | `s3_downloads/2026-06-02_00_00_00` | GRIB hour folders |
| `COMBINED_OUTPUT_ROOT` | `output/combined_fastgrib_pipeline_tiles` | Demo tile output |
| `DATA_TILE_WORKERS` | CPU count | Tile write parallelism |
| `FORECAST_HOURS` | all `f*` dirs | Subset of hours |

## Development layout

- **Library code:** `src/fastgrib_tiles/`
- **Native extension:** `src/fastgrib_tiles/native/fastgrib_native.cpp` → import `fastgrib_native`
- **Demos / benchmarks:** `scripts/`
- **Generated outputs:** `output/` (gitignored)
- **JSON benchmarks / notes:** `logs/`

## Troubleshooting

### `ModuleNotFoundError: fastgrib_native`

The extension did not build. Install build tools and rerun `pip install -e .`.

### `ModuleNotFoundError: fastgrib_tiles`

Run from repo root after editable install, or set `PYTHONPATH=src` (not recommended for daily use).

### Torch MPS on Linux Docker

Use CPU Torch in containers; see [docker/README.md](../docker/README.md).

### pygrib / ECCODES

Only needed for validation scripts. On macOS, pygrib often works via conda; on Linux use `libeccodes-dev` (see AWS Docker image).
