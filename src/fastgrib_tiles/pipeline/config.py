from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from fastgrib_tiles.extractor import DEFAULT_LAYER_ORDER, best_torch_device


@dataclass
class PipelineConfig:
    """Configuration for the fast GRIB → Web Mercator data-tile pipeline."""

    base_cache_dir: Path
    output_root: Path = Path("output/combined_fastgrib_pipeline_tiles")
    hours: tuple[str, ...] = ()
    max_hours: int = 5
    products: tuple[str, ...] = ("wave", "wind", "current")
    device: str | None = None
    tile_workers: int = field(default_factory=lambda: max(1, os.cpu_count() or 8))
    process_start_method: str = "fork"
    zoom_levels: tuple[int, ...] = (2, 3, 4)
    webp_quality: int = 70
    webp_lossless: bool = False
    summary_path: Path | None = None

    layer_order: tuple[str, ...] = DEFAULT_LAYER_ORDER

    def resolved_device(self) -> str:
        return self.device or str(best_torch_device())

    def resolved_summary_path(self) -> Path:
        return self.summary_path or (self.output_root / "summary.json")

    def discover_hours(self) -> list[str]:
        if self.hours:
            return list(self.hours)
        discovered = sorted(
            path.name for path in self.base_cache_dir.glob("f*") if path.is_dir()
        )
        return discovered[: self.max_hours]

    def validate(self) -> None:
        valid_products = {"wave", "wind", "current"}
        unknown = set(self.products) - valid_products
        if unknown:
            raise ValueError(f"Unknown products: {', '.join(sorted(unknown))}")
        if not self.base_cache_dir.is_dir():
            raise FileNotFoundError(f"base cache dir not found: {self.base_cache_dir}")
        if self.max_hours < 1:
            raise ValueError("max-hours must be at least 1")
