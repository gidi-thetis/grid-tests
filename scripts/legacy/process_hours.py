from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


BASE_CACHE_DIR = Path(os.getenv("BASE_CACHE_DIR", "s3_downloads/2026-06-02_00_00_00"))
OUTPUT_ROOT = Path(os.getenv("MULTI_OUTPUT_ROOT", "output_tiles_multi"))
HOURS = tuple(
    hour.strip()
    for hour in os.getenv("FORECAST_HOURS", "f000,f001,f002,f003,f004").split(",")
    if hour.strip()
)
HOUR_CONCURRENCY = max(1, int(os.getenv("HOUR_CONCURRENCY", "1")))

# Keep per-hour subprocesses smaller than the single-hour benchmark so multiple
# hours can run at once without every stage fighting for the same CPU cores.
PER_HOUR_ENV = {
    "ZOOM_LEVELS": os.getenv("ZOOM_LEVELS", "2,3,4"),
    "OUTPUT_FORMAT": os.getenv("OUTPUT_FORMAT", "WEBP"),
    "TILE_WORKERS": os.getenv("PER_HOUR_TILE_WORKERS", "12"),
    "DECODE_WORKERS": os.getenv("PER_HOUR_DECODE_WORKERS", "6"),
    "MAX_PENDING_TILE_LAYERS": os.getenv("PER_HOUR_MAX_PENDING_TILE_LAYERS", "6"),
    "MAX_PENDING_DECODE_LAYERS": os.getenv("PER_HOUR_MAX_PENDING_DECODE_LAYERS", "8"),
    "PROCESS_START_METHOD": os.getenv("PROCESS_START_METHOD", "fork"),
}


@dataclass
class HourResult:
    hour: str
    elapsed: float
    run_total: float | None
    processed_layers: int | None
    total_tiles: int | None
    output_dir: Path
    stdout_path: Path


def parse_metric(pattern: str, output: str) -> float | None:
    match = re.search(pattern, output)
    if match is None:
        return None
    return float(match.group(1))


def parse_int(pattern: str, output: str) -> int | None:
    match = re.search(pattern, output)
    if match is None:
        return None
    return int(match.group(1))


def process_hour(hour: str) -> HourResult:
    input_dir = BASE_CACHE_DIR / hour
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Missing cached forecast-hour directory: {input_dir}")

    output_dir = OUTPUT_ROOT / hour
    log_dir = OUTPUT_ROOT / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(PER_HOUR_ENV)
    env["GRIB_INPUT_PATH"] = str(input_dir)
    env["OUTPUT_DIRNAME"] = str(output_dir)

    started = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "main.py"],
        cwd=Path(__file__).parent,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    elapsed = time.perf_counter() - started
    combined_output = proc.stdout + proc.stderr
    stdout_path = log_dir / f"{hour}.log"
    stdout_path.write_text(combined_output)

    if proc.returncode != 0:
        raise RuntimeError(
            f"{hour} failed with exit code {proc.returncode}; see {stdout_path}"
        )

    return HourResult(
        hour=hour,
        elapsed=elapsed,
        run_total=parse_metric(r"run_total:\s+([0-9.]+)", combined_output),
        processed_layers=parse_int(r"Processed\s+(\d+)\s+layer", combined_output),
        total_tiles=parse_int(r"Total compressed tiles written:\s+(\d+)", combined_output),
        output_dir=output_dir,
        stdout_path=stdout_path,
    )


def main() -> None:
    started = time.perf_counter()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Processing {len(HOURS)} forecast hour(s): {', '.join(HOURS)}")
    print(f"Input cache: {BASE_CACHE_DIR}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Hour concurrency: {HOUR_CONCURRENCY}")
    print(
        "Per-hour workers: "
        f"decode={PER_HOUR_ENV['DECODE_WORKERS']}, "
        f"tile={PER_HOUR_ENV['TILE_WORKERS']}"
    )

    results: list[HourResult] = []
    with ProcessPoolExecutor(max_workers=HOUR_CONCURRENCY) as executor:
        futures = {executor.submit(process_hour, hour): hour for hour in HOURS}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"{result.hour}: elapsed={result.elapsed:.3f}s, "
                f"run_total={result.run_total}, "
                f"layers={result.processed_layers}, "
                f"tiles={result.total_tiles}"
            )

    elapsed = time.perf_counter() - started
    results.sort(key=lambda result: result.hour)
    print("\nSummary:")
    for result in results:
        print(
            f"  {result.hour}: {result.elapsed:.3f}s, "
            f"{result.processed_layers} layer(s), {result.total_tiles} tile(s), "
            f"log={result.stdout_path}"
        )
    print(f"\nTotal wall time: {elapsed:.3f}s")
    if results:
        total_tiles = sum(result.total_tiles or 0 for result in results)
        total_layers = sum(result.processed_layers or 0 for result in results)
        print(f"Total layers: {total_layers}")
        print(f"Total tiles: {total_tiles}")
        print(f"Throughput: {len(results) / elapsed:.3f} forecast-hour(s)/s")


if __name__ == "__main__":
    main()
