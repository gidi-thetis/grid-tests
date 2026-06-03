from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_ROOT = Path(os.getenv("BENCHMARK_RUN_ROOT", "/tmp/grib-benchmark"))


@dataclass(frozen=True)
class BenchmarkCase:
    product: str
    mode: str
    output_dir: Path
    env: dict[str, str]


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def run_command(command: list[str], *, env: dict[str, str] | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[{now_iso()}] RUN {' '.join(command)}", flush=True)
    proc = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - started
    print(proc.stdout, end="", flush=True)
    print(
        f"[{now_iso()}] DONE exit={proc.returncode} elapsed={elapsed:.6f}s {' '.join(command)}",
        flush=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit {proc.returncode}: {' '.join(command)}")
    return {"command": command, "elapsedSeconds": elapsed, "stdout": proc.stdout}


def s3_sync(source: str, destination: str, *, include: list[str] | None = None) -> dict[str, Any]:
    command = ["aws", "s3", "sync", source, destination, "--no-progress"]
    if include:
        command.extend(["--exclude", "*"])
        for pattern in include:
            command.extend(["--include", pattern])
    return run_command(command)


def directory_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def tile_stats(path: Path) -> dict[str, Any]:
    by_zoom: dict[str, dict[str, float]] = {}
    files = sorted(path.glob("f*/*/*/*.webp"))
    for file in files:
        zoom = file.relative_to(path).parts[1]
        zoom_stats = by_zoom.setdefault(zoom, {"count": 0, "bytes": 0})
        zoom_stats["count"] += 1
        zoom_stats["bytes"] += file.stat().st_size

    for stats in by_zoom.values():
        stats["averageBytes"] = stats["bytes"] / stats["count"] if stats["count"] else 0

    total_bytes = sum(stats["bytes"] for stats in by_zoom.values())
    total_count = sum(stats["count"] for stats in by_zoom.values())
    return {
        "tileCount": total_count,
        "totalBytes": total_bytes,
        "averageBytes": total_bytes / total_count if total_count else 0,
        "byZoom": by_zoom,
    }


def read_case_summary(case: BenchmarkCase) -> dict[str, Any]:
    summary_path = case.output_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    result_elapsed = sum(float(result["elapsed"]) for result in summary.get("results", []))
    stage_totals: dict[str, float] = {}
    for result in summary.get("results", []):
        for stage, seconds in result.get("stageTimes", {}).items():
            stage_totals[stage] = stage_totals.get(stage, 0.0) + float(seconds)

    total_stage_seconds = sum(stage_totals.values())
    if result_elapsed:
        stage_totals["otherUnmeasured"] = max(0.0, result_elapsed - total_stage_seconds)

    return {
        "product": case.product,
        "mode": case.mode,
        "outputDir": str(case.output_dir),
        "summary": summary,
        "resultElapsedSeconds": result_elapsed,
        "stageTotalsSeconds": stage_totals,
        "stagePercentages": {
            key: (value / result_elapsed * 100.0 if result_elapsed else 0.0)
            for key, value in stage_totals.items()
        },
        "tileStats": tile_stats(case.output_dir),
        "outputBytesOnDisk": directory_size(case.output_dir),
    }


def write_stage_csv(results: list[dict[str, Any]], output_path: Path) -> None:
    stages = sorted(
        {
            stage
            for result in results
            for stage in result.get("stageTotalsSeconds", {}).keys()
        }
    )
    with output_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["product", "mode", "elapsedSeconds", "tileCount", "totalBytes", *stages])
        for result in results:
            writer.writerow(
                [
                    result["product"],
                    result["mode"],
                    f'{result["resultElapsedSeconds"]:.6f}',
                    result["tileStats"]["tileCount"],
                    result["tileStats"]["totalBytes"],
                    *[
                        f'{result["stageTotalsSeconds"].get(stage, 0.0):.6f}'
                        for stage in stages
                    ],
                ]
            )


def build_cases(args: argparse.Namespace, output_root: Path, cache_dir: Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    hours = ",".join(args.hours)
    common_env = {
        **os.environ,
        "BASE_CACHE_DIR": str(cache_dir),
        "FORECAST_HOURS": hours,
        "DATA_TILE_FORMAT": "WEBP",
        "DATA_TILE_WEBP_QUALITY": str(args.lossy_quality),
        "DATA_TILE_WEBP_METHOD": str(args.webp_method),
        "PROCESS_START_METHOD": args.process_start_method,
    }
    if args.tile_workers:
        common_env["DATA_TILE_WORKERS"] = str(args.tile_workers)

    for mode in args.modes:
        for product in args.products:
            output_dir = output_root / f"{product}_{mode}"
            env = common_env.copy()
            env["DATA_FORECAST_OUTPUT_DIR"] = str(output_dir)
            env["DATA_TILE_WEBP_LOSSLESS"] = "1" if mode == "lossless" else "0"
            if product in {"wind", "current"}:
                env["VECTOR_PRODUCT"] = product
            cases.append(BenchmarkCase(product=product, mode=mode, output_dir=output_dir, env=env))
    return cases


def run_case(case: BenchmarkCase) -> dict[str, Any]:
    if case.output_dir.exists():
        shutil.rmtree(case.output_dir)
    case.output_dir.parent.mkdir(parents=True, exist_ok=True)
    module = (
        "fastgrib_tiles.packing.wave" if case.product == "wave" else "fastgrib_tiles.packing.vector"
    )
    command_result = run_command([sys.executable, "-m", module], env=case.env)
    summary = read_case_summary(case)
    summary["commandElapsedSeconds"] = command_result["elapsedSeconds"]
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download GRIBs, benchmark tile products, upload results.")
    parser.add_argument("--s3-input", default=os.getenv("S3_INPUT_PREFIX", ""), help="S3 prefix containing fXXX folders.")
    parser.add_argument("--s3-output", default=os.getenv("S3_OUTPUT_PREFIX", ""), help="S3 prefix for benchmark outputs.")
    parser.add_argument("--hours", default=os.getenv("FORECAST_HOURS", "f000,f001,f002,f003,f004"))
    parser.add_argument("--products", default=os.getenv("BENCHMARK_PRODUCTS", "wave,wind,current"))
    parser.add_argument("--modes", default=os.getenv("BENCHMARK_MODES", "lossy,lossless"))
    parser.add_argument("--lossy-quality", type=int, default=int(os.getenv("DATA_TILE_WEBP_QUALITY", "70")))
    parser.add_argument("--webp-method", type=int, default=int(os.getenv("DATA_TILE_WEBP_METHOD", "0")))
    parser.add_argument("--tile-workers", type=int, default=int(os.getenv("DATA_TILE_WORKERS", "0")) or None)
    parser.add_argument("--run-id", default=os.getenv("BENCHMARK_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    parser.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    parser.add_argument("--skip-download", action="store_true", default=os.getenv("SKIP_DOWNLOAD", "0") == "1")
    parser.add_argument("--skip-upload", action="store_true", default=os.getenv("SKIP_UPLOAD", "0") == "1")
    parser.add_argument(
        "--upload-scope",
        choices=("reports", "reports-and-tiles", "everything"),
        default=os.getenv("UPLOAD_SCOPE", "reports"),
    )
    parser.add_argument("--process-start-method", default=os.getenv("PROCESS_START_METHOD", "fork"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.hours = parse_csv(args.hours)
    args.products = parse_csv(args.products)
    args.modes = parse_csv(args.modes)

    run_root = Path(args.run_root) / args.run_id
    cache_dir = run_root / "grib-cache"
    output_root = run_root / "outputs"
    report_dir = run_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    run_started = time.perf_counter()
    manifest: dict[str, Any] = {
        "runId": args.run_id,
        "startedAt": now_iso(),
        "host": {
            "platform": platform.platform(),
            "python": sys.version,
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpuCount": os.cpu_count(),
        },
        "configuration": {
            "s3Input": args.s3_input,
            "s3Output": args.s3_output,
            "hours": args.hours,
            "products": args.products,
            "modes": args.modes,
            "lossyQuality": args.lossy_quality,
            "webpMethod": args.webp_method,
            "tileWorkers": args.tile_workers or os.cpu_count(),
            "processStartMethod": args.process_start_method,
            "uploadScope": args.upload_scope,
        },
    }

    if not args.skip_download:
        if not args.s3_input:
            raise RuntimeError("S3 input prefix is required unless --skip-download is set.")
        cache_dir.mkdir(parents=True, exist_ok=True)
        download_started = time.perf_counter()
        include_patterns = [f"{hour}/*.grib2" for hour in args.hours]
        download = s3_sync(args.s3_input.rstrip("/") + "/", str(cache_dir), include=include_patterns)
        manifest["download"] = {
            "elapsedSeconds": time.perf_counter() - download_started,
            "commandElapsedSeconds": download["elapsedSeconds"],
            "cacheBytes": directory_size(cache_dir),
        }
    else:
        manifest["download"] = {"skipped": True, "cacheDir": str(cache_dir)}

    cases = build_cases(args, output_root, cache_dir)
    results: list[dict[str, Any]] = []
    for case in cases:
        print(f"[{now_iso()}] BENCHMARK product={case.product} mode={case.mode}", flush=True)
        results.append(run_case(case))

    manifest["benchmarks"] = results
    manifest["finishedAt"] = now_iso()
    manifest["elapsedSeconds"] = time.perf_counter() - run_started

    manifest_path = report_dir / "benchmark_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    write_stage_csv(results, report_dir / "stage_summary.csv")

    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

    if not args.skip_upload:
        if not args.s3_output:
            raise RuntimeError("S3 output prefix is required unless --skip-upload is set.")
        destination = args.s3_output.rstrip("/") + f"/{args.run_id}/"
        upload_started = time.perf_counter()
        if args.upload_scope == "reports":
            upload = s3_sync(str(report_dir), destination.rstrip("/") + "/reports")
        elif args.upload_scope == "reports-and-tiles":
            upload_reports = s3_sync(str(report_dir), destination.rstrip("/") + "/reports")
            upload_outputs = s3_sync(str(output_root), destination.rstrip("/") + "/outputs")
            upload = {
                "elapsedSeconds": upload_reports["elapsedSeconds"] + upload_outputs["elapsedSeconds"]
            }
        else:
            upload = s3_sync(str(run_root), destination)
        manifest["upload"] = {
            "elapsedSeconds": time.perf_counter() - upload_started,
            "commandElapsedSeconds": upload["elapsedSeconds"],
            "destination": destination,
            "scope": args.upload_scope,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        s3_sync(str(report_dir), destination.rstrip("/") + "/reports")


if __name__ == "__main__":
    main()
