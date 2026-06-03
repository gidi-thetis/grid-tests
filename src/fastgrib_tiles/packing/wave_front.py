from __future__ import annotations

import os

from fastgrib_tiles.packing import tiles as base

# R = mean wave direction, G = significant wave height, B = mean wave period.
# Alpha remains the valid ocean mask. These are better inputs for Windy-style
# moving wave fronts than ocean current u/v.
base.CHANNEL_SPECS = (
    {
        "channel": "R",
        "id": "wave_direction",
        "selector": {"shortName": "mwd"},
        "min": float(os.getenv("WAVE_DIRECTION_MIN", "0.0")),
        "max": float(os.getenv("WAVE_DIRECTION_MAX", "360.0")),
        "units": "degrees",
    },
    {
        "channel": "G",
        "id": "wave_height",
        "selector": {"shortName": "swh"},
        "min": float(os.getenv("WAVE_HEIGHT_MIN", "0.0")),
        "max": float(os.getenv("WAVE_HEIGHT_MAX", "20.0")),
        "units": "m",
    },
    {
        "channel": "B",
        "id": "wave_period",
        "selector": {"shortName": "mwp"},
        "min": float(os.getenv("WAVE_PERIOD_MIN", "0.0")),
        "max": float(os.getenv("WAVE_PERIOD_MAX", "30.0")),
        "units": "s",
    },
)

from fastgrib_tiles.packing import data_forecast as forecast  # noqa: E402


def main() -> None:
    forecast.OUTPUT_ROOT = forecast.Path(
        os.getenv("DATA_FORECAST_OUTPUT_DIR", "data_tiles_wave_front_forecast")
    )
    forecast.main()


if __name__ == "__main__":
    main()
