"""Log WSDOT road-weather station readings near each pass (Traveler API "Scanweb").

The API returns current readings only, so this builds a history like
log_passes does. Units are metric (degC, mm, as WSDOT sends them). Readings include air temperature, precipitation type,
intensity and 1-24h totals, snow depth, and pavement surface/sub-surface
sensors (kept as raw JSON until we know which fields are reliable).

Saves at most about hourly, one gzipped CSV per save:
data/raw/wsdot_weather/YYYY/MM/DD/HHMM.csv.gz

    uv run python -m passcast.wsdot_weather [--force]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from passcast.log_passes import parse_ms_date
from passcast.passes import PASSES

API = "https://www.wsdot.wa.gov/traffic/api/api/Scanweb"
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "wsdot_weather"
NEAR_KM = 8.0
SAVE_EVERY = pd.Timedelta(minutes=50)

SCALARS = [
    "StationId", "StationName", "Latitude", "Longitude", "Elevation", "AirTemperature",
    "RelativeHumidty", "AverageWindSpeed", "AverageWindDirection", "WindGust", "Visibility",
    "PrecipitationIntensity", "PrecipitationType", "PrecipitationPast1Hour",
    "PrecipitationPast3Hours", "PrecipitationPast6Hours", "PrecipitationPast12Hours",
    "PrecipitationPast24Hours", "PrecipitationAccumulation", "BarometricPressure", "SnowDepth",
]


def _km(lat1, lon1, lat2, lon2) -> float:
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


def nearest_pass(lat, lon) -> tuple[str | None, float]:
    """The tracked pass (open in winter) nearest a station, if within NEAR_KM."""
    if lat is None or lon is None:
        return None, math.inf
    best = min(((p.key, _km(lat, lon, p.lat, p.lon)) for p in PASSES.values() if not p.winter_closed),
               key=lambda kv: kv[1])
    return best if best[1] <= NEAR_KM else (None, best[1])


def reading_utc(value) -> str | None:
    """Scanweb ReadingTime is Pacific local time without an offset
    ('2026-12-18T21:45:00'); older WSDOT APIs use /Date(ms)/. Return ISO UTC."""
    if not value:
        return None
    if str(value).startswith("/Date("):
        return parse_ms_date(value)
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        t = t.tz_localize("America/Los_Angeles", ambiguous="NaT", nonexistent="NaT")
    return None if pd.isna(t) else t.tz_convert("UTC").isoformat()


def to_rows(payload: list[dict], fetched: datetime) -> pd.DataFrame:
    rows = []
    for r in payload:
        key, dist = nearest_pass(r.get("Latitude"), r.get("Longitude"))
        if key is None:
            continue
        row = {"fetched_utc": fetched.isoformat(), "pass_key": key, "distance_km": round(dist, 2),
               "reading_utc": reading_utc(r.get("ReadingTime"))}
        row.update({c: r.get(c) for c in SCALARS})
        row["surface_json"] = json.dumps(r.get("SurfaceMeasurements"), separators=(",", ":"))
        row["subsurface_json"] = json.dumps(r.get("SubSurfaceMeasurements"), separators=(",", ":"))
        rows.append(row)
    return pd.DataFrame(rows)


def last_saved(out_dir: Path = OUT_DIR) -> pd.Timestamp | None:
    files = sorted(out_dir.glob("*/*/*/*.csv.gz"))
    if not files:
        return None
    y, m, d, hm = files[-1].parts[-4:]
    return pd.Timestamp(f"{y}-{m}-{d} {hm[:2]}:{hm[2:4]}", tz="UTC")


def log(force: bool = False, out_dir: Path = OUT_DIR) -> Path | None:
    fetched = datetime.now(timezone.utc).replace(microsecond=0)
    prev = last_saved(out_dir)
    if not force and prev is not None and pd.Timestamp(fetched) - prev < SAVE_EVERY:
        print(f"WSDOT weather: last saved {prev}, not due yet")
        return None
    load_dotenv()
    code = os.environ.get("WSDOT_ACCESS_CODE")
    if not code:
        raise SystemExit("Set WSDOT_ACCESS_CODE (see .env.example)")
    r = requests.get(API, params={"AccessCode": code}, timeout=60)
    r.raise_for_status()
    df = to_rows(r.json(), fetched)
    out = out_dir / fetched.strftime("%Y/%m/%d/%H%M.csv.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"WSDOT weather: {len(df)} stations near passes -> {out}")
    if not df.empty:
        print(df.groupby("pass_key")["StationName"].agg(lambda s: "; ".join(sorted(set(map(str, s))))).to_string())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    log(force=ap.parse_args().force)


if __name__ == "__main__":
    main()
