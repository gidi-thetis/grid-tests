from __future__ import annotations

import argparse

from . import smoke_args, tiles_args


def main(argv: list[str] | None = None) -> int:
    from . import smoke, tiles

    parser = argparse.ArgumentParser(prog="fastgrib")
    sub = parser.add_subparsers(dest="command", required=True)
    smoke_p = sub.add_parser("smoke")
    smoke_args.add_arguments(smoke_p)
    smoke_p.set_defaults(func=smoke.run)
    tiles_p = sub.add_parser("tiles")
    tiles_args.add_arguments(tiles_p)
    tiles_p.set_defaults(func=tiles.run)
    args = parser.parse_args(argv)
    return int(args.func(args))


def main_smoke() -> None:
    from .smoke import main

    main()


def main_tiles() -> None:
    from .tiles import main

    main()
