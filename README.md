# fastgrib-tiles

Fast GRIB2 JPEG2000 extraction and Web Mercator **RGBA data tiles** for wave, wind, and ocean-current animation.

The installable library lives under `src/fastgrib_tiles/`. Research demos, benchmarks, and legacy tooling are under `scripts/`.

## Repository layout

```text
.
├── README.md                 # This file
├── doc/                      # Design notes and guides
├── docker/                   # Container build and run instructions
├── logs/                     # Experiment logs and benchmark JSON
├── output/                   # Generated tiles and pipeline artifacts (gitignored)
├── scripts/
│   ├── benchmarks/           # Decode timing experiments
│   ├── demos/                # End-to-end pipeline demos
│   ├── legacy/               # Early pygrib tile prototypes
│   ├── viewers/              # HTML tile viewers
│   └── aws/                  # AWS benchmark runner and deploy helpers
├── src/fastgrib_tiles/       # Python package
│   ├── extractor.py          # Native index + JPEG2000 decode API
│   ├── cli.py                # `fastgrib-smoke` CLI
│   ├── native/               # C++ pybind11 indexer (`fastgrib_native` extension)
│   └── packing/              # Projection, RGBA pack, tile writers
├── s3_downloads/             # Local GRIB cache (gitignored)
├── pyproject.toml
├── setup.py
└── requirements.txt
```

## Quick start

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install the package (editable)

```bash
pip install -U pip
pip install -e ".[validation]"
```

`[validation]` adds `pygrib` for benchmark scripts that compare against ECCODES. The core extractor does **not** need pygrib at runtime.

### 3. Smoke test

Point at a cached forecast run (hour folders `f000`, `f001`, …):

```bash
fastgrib-smoke \
  --base-cache-dir s3_downloads/2026-06-02_00_00_00 \
  --hours f000 \
  --summaries
```

On Apple Silicon, MPS is used automatically when available. Pass `--device cpu` to force CPU.

### 4. Full fast pipeline (primary CLI)

```bash
fastgrib-tiles \
  --base-cache-dir s3_downloads/2026-06-02_00_00_00 \
  --output output/combined_fastgrib_pipeline_tiles \
  --max-hours 5
```

Or with the unified CLI: `fastgrib tiles --help`

Common options: `--hours f000,f001`, `--products wave,wind,current`, `--device mps`,
`--tile-workers 12`, `--zoom-levels 2,3,4`, `--webp-quality 70`.

Legacy script wrapper: `python scripts/demos/combined_fastgrib_pipeline_demo.py`

## Documentation

| Document | Description |
|----------|-------------|
| [doc/install.md](doc/install.md) | Build, install, and development workflow |
| [doc/design.md](doc/design.md) | Low-level GRIB extractor design |
| [doc/package_overview.md](doc/package_overview.md) | Package API summary |
| [doc/aws_benchmark.md](doc/aws_benchmark.md) | AWS EC2 benchmark setup |
| [docker/README.md](docker/README.md) | Docker build and run |
| [logs/RESEARCH_LOG.md](logs/RESEARCH_LOG.md) | Performance research notes |

## Python API

```python
from fastgrib_tiles import decode_hour, native_scan_hour

arrays, timings = decode_hour("s3_downloads/2026-06-02_00_00_00", "f000")
```

## License

Internal research project; add a license file before public distribution.
