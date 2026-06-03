from __future__ import annotations

import argparse


def hours(value: str) -> tuple[str, ...]:
    return tuple(h.strip() for h in value.split(",") if h.strip())


def products(value: str) -> tuple[str, ...]:
    return tuple(p.strip().lower() for p in value.split(",") if p.strip())


def zoom_levels(value: str) -> tuple[int, ...]:
    levels = tuple(int(z.strip()) for z in value.split(",") if z.strip())
    if not levels:
        raise argparse.ArgumentTypeError("at least one zoom level is required")
    return tuple(sorted(levels))
