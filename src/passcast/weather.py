"""Download hourly weather for each pass from Open-Meteo (no API key needed).

Historical: archive API (reanalysis = what actually happened).
For a model used on live forecasts, consider the Historical Forecast API instead
(HISTORICAL_FORECAST_URL), which returns what models *predicted* at the time.
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import tarfile
import time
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


def _get(url: str, params: dict, retries: int = 10) -> requests.Response:
    """GET with back-off on 429. Open-Meteo's free tier limits calls per minute,
    hour and day, and long multi-variable requests count as several calls.
    The daily limit won't clear by waiting, so that one fails immediately."""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=(10, 45))  # stalled reads retry sooner
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt == retries - 1:
                raise
            print(f"  {type(e).__name__}; retrying in 10s", flush=True)
            time.sleep(10)
            continue
        if r.status_code >= 500 and attempt < retries - 1:
            time.sleep(30)
            continue
        if r.status_code != 429:
            r.raise_for_status()
            return r
        if "daily" in r.text.lower():
            raise RuntimeError(f"Open-Meteo daily limit reached: {r.text[:200]}")
        wait = min(65 * (attempt + 1), 600)
        print(f"  rate limited ({r.text[:120]}); waiting {wait}s", flush=True)
        time.sleep(wait)
    r.raise_for_status()
    return r


def fetch_hourly(url: str, lat: float, lon: float, elevation_m: float, variables: list[str], **params) -> pd.DataFrame:
    r = _get(url, {
        "latitude": lat,
        "longitude": lon,
        "elevation": elevation_m,          # downscale to pass elevation
        "hourly": ",".join(variables),
        "timezone": "UTC",
        "temperature_unit": "fahrenheit",
        "precipitation_unit": "inch",
        "wind_speed_unit": "mph",
        **params,
    })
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
    # One request per pass per year keeps each request under the rate limit.
    edges = list(pd.date_range(start, end, freq="YS")) or []
    bounds = sorted({pd.Timestamp(start), *edges, pd.Timestamp(end) + pd.Timedelta(days=1)})
    # Each chunk is cached, so an interrupted download resumes where it stopped.
    cache = RAW_DIR / "weather_cache" / source
    cache.mkdir(parents=True, exist_ok=True)
    for p in (PASSES[k] for k in keys or default_pass_keys()):
        parts = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            a_s, b_s = a.strftime("%Y-%m-%d"), (b - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            chunk = cache / f"{p.key}_{a_s}_{b_s}.csv"
            if chunk.exists():
                parts.append(pd.read_csv(chunk, parse_dates=["time_utc"]))
                continue
            print(f"{p.key} {a_s}..{b_s}", flush=True)
            df = fetch_hourly(url, p.lat, p.lon, p.elevation_ft * 0.3048, variables,
                              start_date=a_s, end_date=b_s)
            df.to_csv(chunk, index=False)
            parts.append(df)
        df = pd.concat(parts, ignore_index=True)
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


def load_weather(source: str = "archive", keys: list[str] | None = None) -> pd.DataFrame:
    """Read downloaded per-pass weather CSVs into one frame (time_utc is UTC)."""
    files = sorted(RAW_DIR.glob(f"weather_{source}_*.csv"))
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    return df[df["pass_key"].isin(keys)] if keys else df


def season_snow_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Snowfall (inches) per pass per winter season, Oct-May only, for sanity checks
    against published averages."""
    from passcast.features import season_of
    d = df[df["time_utc"].dt.month.isin([10, 11, 12, 1, 2, 3, 4, 5])]
    return (d.assign(season=season_of(d["time_utc"]))
             .pivot_table(index="season", columns="pass_key", values="snowfall", aggfunc="sum")
             .round(0))


GITHUB_REPO = "mumblepins/pass-caster"
RELEASE_TAG = "weather-data"


def _github_token() -> str | None:
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if tok:
        return tok
    try:
        return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True,
                              check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def fetch_release(dest: Path = RAW_DIR, tag: str = RELEASE_TAG) -> None:
    """Download the weather CSVs that the 'Download weather history' workflow
    published to the weather-data release, and unpack them into data/raw/."""
    headers = {"Accept": "application/vnd.github+json"}
    if tok := _github_token():
        headers["Authorization"] = f"Bearer {tok}"
    api = f"https://api.github.com/repos/{GITHUB_REPO}/releases/tags/{tag}"
    r = requests.get(api, headers=headers, timeout=30)
    r.raise_for_status()
    dest.mkdir(parents=True, exist_ok=True)
    for asset in r.json()["assets"]:
        a = requests.get(asset["url"], headers=headers | {"Accept": "application/octet-stream"},
                         timeout=300)
        a.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(a.content), mode="r:gz") as tar:
            tar.extractall(dest, filter="data")
        print(f"{asset['name']} -> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-release", nargs="?", const=RELEASE_TAG, metavar="TAG",
                    help="download a data release (default weather-data; nbm-data for NBM) instead of calling Open-Meteo")
    ap.add_argument("--start", help="YYYY-MM-DD")
    ap.add_argument("--end", help="YYYY-MM-DD")
    ap.add_argument("--source", choices=["archive", "historical_forecast"], default="archive")
    ap.add_argument("--passes", nargs="*", help="pass keys (default: all open in winter)")
    a = ap.parse_args()
    if a.fetch_release:
        return fetch_release(tag=a.fetch_release)
    if not (a.start and a.end):
        ap.error("--start and --end are required")
    download_history(a.start, a.end, a.source, a.passes)


if __name__ == "__main__":
    main()
