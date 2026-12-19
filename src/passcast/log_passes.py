"""Poll the WSDOT Mountain Pass Conditions API and append to data/raw/pass_log.csv.

Logs every pass WSDOT reports, not just the ones in passes.PASSES, so history
builds up for passes we may model later. Passes are keyed by WSDOT ID (see
passes.pass_key); stored levels are a convenience, labels.load_pass_log
re-derives them from the text.

Run every ~15 minutes (see .github/workflows/log_passes.yml). WSDOT asks for
low-volume use, so don't poll more often than that.
"""

from __future__ import annotations

import csv
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from passcast.labels import parse_report
from passcast.passes import pass_key

API = (
    "https://wsdot.wa.gov/Traffic/api/MountainPassConditions/"
    "MountainPassConditionsREST.svc/GetMountainPassConditionsAsJson"
)
LOG_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "pass_log.csv"

FIELDS = [
    "observed_utc", "wsdot_updated_utc", "pass_key", "pass_name", "pass_id",
    "restriction1_dir", "restriction1_text", "restriction2_dir", "restriction2_text",
    "level1", "level2", "level", "road_condition", "weather_condition",
    "temperature_f", "travel_advisory_active",
    "latitude", "longitude", "elevation_ft", "seasonal", "closure_cause",
]

_MS_DATE = re.compile(r"/Date\((-?\d+)([+-]\d{4})?\)/")


def parse_ms_date(s: str | None) -> str | None:
    """WSDOT returns dates like /Date(1702900000000-0800)/ -> ISO UTC string."""
    if not s:
        return None
    m = _MS_DATE.match(s)
    if not m:
        return None
    return datetime.fromtimestamp(int(m.group(1)) / 1000, tz=timezone.utc).isoformat()


def fetch(access_code: str) -> list[dict]:
    r = requests.get(API, params={"AccessCode": access_code}, timeout=30)
    r.raise_for_status()
    return r.json()


def to_rows(payload: list[dict], observed: datetime) -> list[dict]:
    rows = []
    for p in payload:
        key = pass_key(p.get("MountainPassName") or "", p.get("MountainPassId"))
        r1 = p.get("RestrictionOne") or {}
        r2 = p.get("RestrictionTwo") or {}
        rep = parse_report(r1.get("RestrictionText"), r2.get("RestrictionText"), p.get("RoadCondition"))
        rows.append({
            "observed_utc": observed.isoformat(),
            "wsdot_updated_utc": parse_ms_date(p.get("DateUpdated")),
            "pass_key": key,
            "pass_name": p.get("MountainPassName"),
            "pass_id": p.get("MountainPassId"),
            "restriction1_dir": r1.get("TravelDirection"),
            "restriction1_text": r1.get("RestrictionText"),
            "restriction2_dir": r2.get("TravelDirection"),
            "restriction2_text": r2.get("RestrictionText"),
            "level1": rep.level1,
            "level2": rep.level2,
            "level": rep.level,
            "road_condition": p.get("RoadCondition"),
            "weather_condition": p.get("WeatherCondition"),
            "temperature_f": p.get("TemperatureInFahrenheit"),
            "travel_advisory_active": p.get("TravelAdvisoryActive"),
            "latitude": p.get("Latitude"),
            "longitude": p.get("Longitude"),
            "elevation_ft": p.get("ElevationInFeet"),
            "seasonal": rep.seasonal,
            "closure_cause": rep.closure_cause,
        })
    return rows


def append(rows: list[dict], path: Path = LOG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), None)
        if header and header != FIELDS:
            # Columns were added since the file was started: rewrite with the new header.
            old = pd.read_csv(path, dtype=str, keep_default_na=False)
            old.reindex(columns=FIELDS).to_csv(path, index=False)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def main() -> None:
    load_dotenv()
    code = os.environ.get("WSDOT_ACCESS_CODE")
    if not code:
        raise SystemExit("Set WSDOT_ACCESS_CODE (see .env.example)")
    rows = to_rows(fetch(code), datetime.now(timezone.utc))
    append(rows)
    print(f"Logged {len(rows)} passes to {LOG_PATH}")


if __name__ == "__main__":
    main()
