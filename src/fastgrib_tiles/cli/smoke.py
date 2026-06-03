from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fastgrib_tiles.extractor import DEFAULT_LAYER_ORDER, best_torch_device, decode_hour

from . import smoke_args
from .parse import hours


def _summarize(values: np.ndarray) -> dict[str, object]:
    finite = np.isfinite(values)
    return {
        "shape": list(values.shape),
        "dtype": str(values.dtype),
        "finite": int(finite.sum()),
        "nan": int(values.size - finite.sum()),
        "min": float(np.nanmin(values)) if finite.any() else None,
        "max": float(np.nanmax(values)) if finite.any() else None,
    }


def run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    base_cache_dir = Path(args.base_cache_dir)
    device = args.device or str(best_torch_device())
    hour_list = hours(args.hours)
    results = []

    for hour in hour_list:
        arrays, result = decode_hour(base_cache_dir, hour, device=device)
        if args.summaries:
            result["summaries"] = {
                layer_id: _summarize(arrays[layer_id]) for layer_id in DEFAULT_LAYER_ORDER
            }
        results.append({"hour": hour, **result})
        print(f"{hour}: elapsed={result['elapsedSeconds']:.3f}s")

    report = {
        "elapsedSeconds": time.perf_counter() - started,
        "baseCacheDir": str(base_cache_dir),
        "device": device,
        "hours": hour_list,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, default=str))
    print(f"wrote {args.output}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="FastGRIB decode smoke test")
    smoke_args.add_arguments(parser)
    raise SystemExit(run(parser.parse_args()))
