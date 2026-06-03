# Docker

Two images are provided under `docker/`. Build from the **repository root** so paths resolve correctly.

## fastgrib-test (CPU smoke test)

Minimal image: installs `fastgrib-tiles` with CPU-only PyTorch and runs `fastgrib-smoke`.

### Build

```bash
docker build -f docker/Dockerfile -t fastgrib-test .
```

### Run

Mount a local GRIB cache (directory containing `f000`, `f001`, …):

```bash
docker run --rm \
  -v "$PWD/s3_downloads/2026-06-02_00_00_00:/data:ro" \
  fastgrib-test
```

Optional overrides:

```bash
docker run --rm \
  -v "$PWD/s3_downloads/2026-06-02_00_00_00:/data:ro" \
  fastgrib-test \
  fastgrib-smoke \
    --base-cache-dir /data \
    --hours f000,f001 \
    --device cpu \
    --summaries \
    --output /tmp/smoke.json
```

Results are written inside the container unless you mount an additional volume for `/tmp`.

### Notes

- Uses CPU Torch (`download.pytorch.org/whl/cpu`) because generic Linux containers do not expose Apple MPS.
- Requires `build-essential` to compile `fastgrib_native`.

## aws-benchmark (EC2 tile benchmarks)

Heavier image with ECCODES/pygrib for comparing legacy pygrib packers against cached S3 GRIB inputs.

### Build

```bash
docker build -f docker/Dockerfile.aws-benchmark -t fastgrib-aws-benchmark .
```

### Run (example)

```bash
docker run --rm \
  -e S3_INPUT_PREFIX=s3://your-bucket/path/to/run/ \
  -e S3_OUTPUT_PREFIX=s3://your-bucket/benchmarks/ \
  -e FORECAST_HOURS=f000,f001 \
  fastgrib-aws-benchmark \
  --help
```

See [doc/aws_benchmark.md](../doc/aws_benchmark.md) and `scripts/aws/` for deploy scripts and environment files.

## .dockerignore

`docker/.dockerignore` excludes large local caches (`s3_downloads`, `output`, `.venv`) from the build context. When building, Docker still uses the context directory you pass (repo root); copy paths in the Dockerfiles are relative to that context.
