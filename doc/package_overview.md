# FastGRIB Tiles Package

This repo now contains an installable Python package for the optimized GRIB unpacking path.

Package name:

```text
fastgrib-tiles
```

Main import:

```python
from fastgrib_tiles import decode_hour, native_scan_hour
```

Native extension:

```text
fastgrib_native
```

## What It Includes

- Native C++/pybind11 GRIB2 indexer.
- mmap/file-mapping based section parsing.
- Direct matching of the six target layers:
  - `wave_mwd`
  - `wave_swh`
  - `wind_10u`
  - `wind_10v`
  - `current_u`
  - `current_v`
- JPEG2000 decode through `imagecodecs`.
- GRIB scaling and bitmap expansion through Torch.
- CLI smoke benchmark: `fastgrib-smoke`.

## Local Install

```bash
python -m pip install -e .
```

Run a smoke test:

```bash
fastgrib-smoke \
  --base-cache-dir s3_downloads/2026-06-02_00_00_00 \
  --hours f000 \
  --device cpu \
  --summaries
```

On Apple Silicon, omit `--device cpu` to use the package default device selection, which prefers MPS.

## Docker Test Image

Build:

```bash
docker build -f Dockerfile.fastgrib-test -t fastgrib-test .
```

Run against locally cached GRIB hours:

```bash
docker run --rm \
  -v "$PWD/s3_downloads/2026-06-02_00_00_00:/data:ro" \
  fastgrib-test
```

The Docker image uses CPU Torch because generic Linux containers do not expose Apple MPS.

## Notes

- `pygrib` is not required for the fast extraction package runtime.
- `pygrib` remains in `requirements.txt` for research validation scripts and legacy demos.
- The C++ extension uses POSIX `mmap` on macOS/Linux and Win32 file mapping on Windows.
