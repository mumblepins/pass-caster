"""Log NWS gridded forecasts (api.weather.gov) for each pass.

The NWS API has no history, so this builds one, like log_passes does for
restrictions. Each run saves one gzipped CSV, data/raw/nws/YYYY/MM/DD/HHMM.csv.gz:
one row per pass per forecast hour for the next 72 hours, with the NWS issue
time, so features can later use the forecast that was current at any moment.

NWS forecasters update grids many times a day; the logger runs every 15 min but
saves at most every SAVE_EVERY (3h) to keep the repository small.

    uv run python -m passcast.nws            # save if due
    uv run python -m passcast.nws --force    # save now
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pandas as pd
import requests

from passcast.passes import PASSES

API = "https://api.weather.gov"
USER_AGENT = "pass-caster/0.1 (personal research project)"
NWS_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "nws"
HORIZON_H = 72
SAVE_EVERY = pd.Timedelta(hours=2, minutes=50)

# NWS property -> (our column, how to spread a multi-hour value, unit conversion)
#   "each": the value holds for every hour (temperature, probability, ...)
#   "split": an accumulation over the period, divided evenly across its hours
_C_TO_F = lambda c: c * 9 / 5 + 32  # noqa: E731
_MM_TO_IN = 1 / 25.4
_KMH_TO_MPH = 0.621371
_M_TO_FT = 3.28084
FIELDS = {
    "temperature": ("temp_f", "each", _C_TO_F),
    "dewpoint": ("dewpoint_f", "each", _C_TO_F),
    "relativeHumidity": ("rh_pct", "each", None),
    "skyCover": ("sky_pct", "each", None),
    "windSpeed": ("wind_mph", "each", _KMH_TO_MPH),
    "windGust": ("gust_mph", "each", _KMH_TO_MPH),
    "probabilityOfPrecipitation": ("pop_pct", "each", None),
    "quantitativePrecipitation": ("qpf_in", "split", _MM_TO_IN),
    "snowfallAmount": ("snow_in", "split", _MM_TO_IN),
    "iceAccumulation": ("ice_in", "split", _MM_TO_IN),
    "snowLevel": ("snow_level_ft", "each", _M_TO_FT),
    "visibility": ("visibility_mi", "each", 1 / 1609.344),
}

_DURATION = re.compile(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?)?$")


def parse_interval(valid_time: str) -> tuple[pd.Timestamp, int]:
    """'2026-12-18T12:00:00+00:00/PT6H' -> (start UTC, 6 hours)."""
    start, dur = valid_time.split("/")
    m = _DURATION.match(dur)
    days, hours = int(m.group(1) or 0), int(m.group(2) or 0)
    return pd.Timestamp(start).tz_convert("UTC"), max(days * 24 + hours, 1)


def _hourly(values: list[dict], mode: str, convert) -> dict[pd.Timestamp, float]:
    out = {}
    for v in values:
        if v.get("value") is None:
            continue
        start, n = parse_interval(v["validTime"])
        x = v["value"]
        if convert is not None:
            x = convert(x) if callable(convert) else x * convert
        if mode == "split":
            x = x / n
        for h in range(n):
            out[start + pd.Timedelta(hours=h)] = x
    return out


def _hourly_codes(values: list[dict], fmt) -> dict[pd.Timestamp, str]:
    out = {}
    for v in values:
        items = [fmt(x) for x in (v.get("value") or []) if x]
        items = [i for i in items if i]
        if not items:
            continue
        start, n = parse_interval(v["validTime"])
        for h in range(n):
            out[start + pd.Timedelta(hours=h)] = ";".join(items)
    return out


def grid_to_rows(props: dict, pass_key: str, fetched: pd.Timestamp) -> pd.DataFrame:
    """One gridpoint response -> hourly rows for the next HORIZON_H hours."""
    now = fetched.floor("h")
    hours = pd.date_range(now, periods=HORIZON_H + 1, freq="h")
    df = pd.DataFrame({"valid_utc": hours})
    for prop, (col, mode, conv) in FIELDS.items():
        series = _hourly(props.get(prop, {}).get("values", []), mode, conv)
        df[col] = df["valid_utc"].map(series)
    # Active NWS hazards (e.g. WS.W = winter storm warning, WW.Y = winter weather advisory)
    hz = _hourly_codes(props.get("hazards", {}).get("values", []),
                       lambda x: f"{x.get('phenomenon')}.{x.get('significance')}")
    wx = _hourly_codes(props.get("weather", {}).get("values", []),
                       lambda x: "|".join(str(x.get(k) or "") for k in ("coverage", "weather", "intensity"))
                       if x.get("weather") else None)
    df["hazards"] = df["valid_utc"].map(hz)
    df["weather"] = df["valid_utc"].map(wx)
    df.insert(0, "pass_key", pass_key)
    df.insert(0, "issued_utc", pd.Timestamp(props["updateTime"]).tz_convert("UTC"))
    df.insert(0, "fetched_utc", fetched)
    df.insert(4, "lead_h", ((df["valid_utc"] - now) / pd.Timedelta(hours=1)).astype(int))
    return df


def fetch_grid(session: requests.Session, office: str, x: int, y: int, retries: int = 4) -> dict:
    """Gridpoint data. The NWS API intermittently returns 5xx; retry a few times."""
    url = f"{API}/gridpoints/{office}/{x},{y}"
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=30)
            if r.status_code < 500:
                r.raise_for_status()
                return r.json()["properties"]
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries - 1:
                raise
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()
    return r.json()["properties"]


def last_saved(nws_dir: Path = NWS_DIR) -> pd.Timestamp | None:
    files = sorted(nws_dir.glob("*/*/*/*.csv.gz"))
    if not files:
        return None
    y, m, d, hm = files[-1].parts[-4:]
    return pd.Timestamp(f"{y}-{m}-{d} {hm[:2]}:{hm[2:4]}", tz="UTC")


def log(force: bool = False, nws_dir: Path = NWS_DIR) -> Path | None:
    fetched = pd.Timestamp.now(tz="UTC").floor("s")
    prev = last_saved(nws_dir)
    if not force and prev is not None and fetched - prev < SAVE_EVERY:
        print(f"NWS: last saved {prev}, not due yet")
        return None
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/geo+json"})
    frames, failed = [], []
    for p in PASSES.values():
        if not p.nws_grid:
            continue
        try:
            frames.append(grid_to_rows(fetch_grid(s, *p.nws_grid), p.key, fetched))
        except Exception as e:  # one bad gridpoint shouldn't lose the others
            failed.append(f"{p.key} ({type(e).__name__})")
        time.sleep(1)
    if not frames:
        raise SystemExit(f"NWS: every gridpoint failed: {failed}")
    out = nws_dir / fetched.strftime("%Y/%m/%d/%H%M.csv.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    print(f"NWS: saved {len(frames)} passes to {out}" + (f"; failed: {failed}" if failed else ""))
    return out


def load_nws(nws_dir: Path = NWS_DIR) -> pd.DataFrame:
    """All saved NWS forecasts in one frame."""
    files = sorted(nws_dir.glob("*/*/*/*.csv.gz"))
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    for c in ("fetched_utc", "issued_utc", "valid_utc"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df


def nws_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Saved NWS forecasts -> runs for features.forecast_run_features.

    A forecast counts as available when we fetched it (the grid's issue time is
    earlier, but we only had it from fetched_utc on).
    """
    out = df.rename(columns={"fetched_utc": "available_utc"}).copy()
    out["base_utc"] = out["available_utc"].dt.floor("h")
    return out[out["valid_utc"] > out["base_utc"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="save even if the last save was recent")
    log(force=ap.parse_args().force)


if __name__ == "__main__":
    main()
