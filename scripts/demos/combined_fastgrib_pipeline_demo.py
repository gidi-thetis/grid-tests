#!/usr/bin/env python3
"""Thin wrapper: prefer `fastgrib-tiles` or `fastgrib tiles` from an installed package."""

from fastgrib_tiles.cli.tiles import main as main_tiles

if __name__ == "__main__":
    main_tiles()
