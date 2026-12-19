"""Download hourly weather for each pass from Open-Meteo (no API key needed).

Historical: archive API (reanalysis = what actually happened).
For a model used on live forecasts, consider the Historical Forecast API instead
(HISTORICAL_FORECAST_URL), which returns what models *predicted* at the time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests

from passcast.passes import PASSES

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

HOURLY_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_gusts_10m",
]
# Only available from forecast / historical-forecast endpoints, not the archive.
FORECAST_ONLY_VARS = ["freezing_level_height"]

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def fetch_hourly(url: str, lat: float, lon: float, elevation_m: float, variables: list[str], **params) -> pd.DataFrame:
    r = requests.get(url, params={
        "latitude": lat,
        "longitude": lon,
        "elevation": elevation_m,          # downscale to pass elevation
        "hourly": ",".join(variables),
        "timezone": "UTC",
        "temperature_unit": "fahrenheit",
        "precipitation_unit": "inch",
        "wind_speed_unit": "mph",
        **params,
    }, timeout=120)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h)
    df["time_utc"] = pd.to_datetime(df.pop("time"), utc=True)
    return df


def default_pass_keys() -> list[str]:
    """Every pass that is open (and reported) in winter."""
    return [k for k, p in PASSES.items() if not p.winter_closed]


def download_history(start: str, end: str, source: str = "archive", keys: list[str] | None = None) -> None:
    url = ARCHIVE_URL if source == "archive" else HISTORICAL_FORECAST_URL
    variables = HOURLY_VARS + ([] if source == "archive" else FORECAST_ONLY_VARS)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for p in (PASSES[k] for k in keys or default_pass_keys()):
        df = fetch_hourly(url, p.lat, p.lon, p.elevation_ft * 0.3048, variables,
                          start_date=start, end_date=end)
        df["pass_key"] = p.key
        out = RAW_DIR / f"weather_{source}_{p.key}.csv"
        df.to_csv(out, index=False)
        print(f"{p.key}: {len(df):,} hours -> {out}")


def live_forecast(pass_key: str, days: int = 3) -> pd.DataFrame:
    p = PASSES[pass_key]
    df = fetch_hourly(FORECAST_URL, p.lat, p.lon, p.elevation_ft * 0.3048,
                      HOURLY_VARS + FORECAST_ONLY_VARS, forecast_days=days, past_days=3)
    df["pass_key"] = pass_key
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
    ap.add_argument("--source", choices=["archive", "historical_forecast"], default="archive")
    ap.add_argument("--passes", nargs="*", help="pass keys (default: all open in winter)")
    a = ap.parse_args()
    download_history(a.start, a.end, a.source, a.passes)


if __name__ == "__main__":
    main()
