"""Backfill archived National Blend of Models (NBM) forecasts at each pass.

NBM is the gridded guidance NWS forecasters start from (2.5 km CONUS); the
AWS Open Data bucket noaa-nbm-grib2-pds keeps every run since May 2020. Each
forecast-hour file is ~150 MB, but its .idx lists byte offsets, so only the
fields we need are downloaded (~1 MB each) and decoded, and only the grid
cells nearest the passes are kept.

Per run (cycle) we take 6-hour steps out to 48 h:
  qpf_6h_in, snow_6h_in      6-hour precipitation and snowfall ending at valid time
  temp_f, temp_sd_f          2 m temperature and its ensemble spread
  gust_mph                   10 m gust
  snow_level_ft              snow level (NBM v4.1+ only, from about 2022)

This gives forecasts with real 6-48 h lead times, unlike Open-Meteo's
historical forecast, which mostly stitches together short-range runs.

    uv sync --group backfill
    uv run python -m passcast.nbm --start 2023-12-01 --end 2023-12-03

The "Backfill NBM forecasts" workflow runs this per winter on GitHub and
publishes nbm_<season>.tar.gz to the nbm-data release; fetch those with

    uv run python -m passcast.nbm --fetch-release
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from passcast.passes import PASSES

BUCKET = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "nbm"
STEPS = range(6, 49, 6)
CYCLES = (0, 12)
# A cycle's 48 h of core files are on AWS roughly 1-2 h after the cycle time.
# Features only use a run from cycle + AVAILABLE_AFTER, so training never sees
# a forecast earlier than it could have been used.
AVAILABLE_AFTER = pd.Timedelta(hours=3)

# (column, VAR, level, extra) -- the forecast-time field depends on the step
FIELDS = [
    ("qpf_6h_in", "APCP", "surface", ""),
    ("snow_6h_in", "ASNOW", "surface", ""),
    ("temp_f", "TMP", "2 m above ground", ""),
    ("temp_sd_f", "TMP", "2 m above ground", "ens std dev"),
    ("gust_mph", "GUST", "10 m above ground", ""),
    ("snow_level_ft", "SNOWLVL", "0 m above mean sea level", ""),
]
ACCUMULATED = {"APCP", "ASNOW"}
CONVERT = {
    "qpf_6h_in": lambda x: x / 25.4,             # kg/m2 (mm) -> in
    "snow_6h_in": lambda x: x * 39.3701,         # m -> in
    "temp_f": lambda x: (x - 273.15) * 9 / 5 + 32,
    "temp_sd_f": lambda x: x * 9 / 5,
    "gust_mph": lambda x: x * 2.23694,           # m/s -> mph
    "snow_level_ft": lambda x: x * 3.28084,
}


def file_url(cycle: pd.Timestamp, step: int) -> str:
    d, h = cycle.strftime("%Y%m%d"), cycle.strftime("%H")
    return f"{BUCKET}/blend.{d}/{h}/core/blend.t{h}z.core.f{step:03d}.co.grib2"


def parse_idx(text: str) -> list[dict]:
    """wgrib2 inventory -> [{var, level, fcst, extra, start, end}] (end inclusive, or None)."""
    rows = []
    for line in text.splitlines():
        parts = line.split(":")
        if len(parts) < 6:
            continue
        rows.append({"start": int(parts[1]), "var": parts[3], "level": parts[4],
                     "fcst": parts[5], "extra": ":".join(parts[6:]).strip(":")})
    for a, b in zip(rows, rows[1:] + [None]):
        a["end"] = b["start"] - 1 if b else None
    return rows


def wanted_messages(idx: list[dict], step: int) -> dict[str, dict]:
    """Pick our fields out of one forecast hour's inventory."""
    out = {}
    for col, var, level, extra in FIELDS:
        fcst = f"{step - 6}-{step} hour acc fcst" if var in ACCUMULATED else f"{step} hour fcst"
        for m in idx:
            if (m["var"], m["level"], m["fcst"], m["extra"]) == (var, level, fcst, extra):
                out[col] = m
                break
    return out


_POINTS: dict[tuple, np.ndarray] = {}


def pass_cells(grb) -> np.ndarray:
    """Flat indices of the grid cells nearest each pass (cached per grid)."""
    key = (grb.Ni, grb.Nj, round(grb.latitudeOfFirstGridPointInDegrees, 3))
    if key not in _POINTS:
        lats, lons = grb.latlons()
        lats, lons = lats.ravel(), np.where(lons.ravel() > 180, lons.ravel() - 360, lons.ravel())
        idx = []
        for p in passes():
            d2 = (lats - p.lat) ** 2 + ((lons - p.lon) * np.cos(np.radians(p.lat))) ** 2
            idx.append(int(np.argmin(d2)))
        _POINTS[key] = np.array(idx)
    return _POINTS[key]


def passes():
    return [p for p in PASSES.values() if not p.winter_closed]


def fetch_step(session: requests.Session, cycle: pd.Timestamp, step: int) -> pd.DataFrame | None:
    import pygrib

    url = file_url(cycle, step)
    r = session.get(url + ".idx", timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    msgs = wanted_messages(parse_idx(r.text), step)
    df = pd.DataFrame({"pass_key": [p.key for p in passes()]})
    for col, m in msgs.items():
        rng = f"bytes={m['start']}-{'' if m['end'] is None else m['end']}"
        data = session.get(url, headers={"Range": rng}, timeout=120)
        data.raise_for_status()
        grb = pygrib.fromstring(data.content)
        vals = np.ma.filled(grb.values.astype(float), np.nan).ravel()[pass_cells(grb)]
        df[col] = CONVERT[col](vals)
    df.insert(0, "step_h", step)
    df.insert(0, "valid_utc", cycle + pd.Timedelta(hours=step))
    df.insert(0, "cycle_utc", cycle)
    return df


def fetch_cycle(cycle: pd.Timestamp, workers: int = 8) -> pd.DataFrame:
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
    with ThreadPoolExecutor(workers) as ex:
        parts = [f for f in ex.map(lambda st: _retry(fetch_step, s, cycle, st), STEPS) if f is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _retry(fn, *args, tries: int = 4):
    import time
    for i in range(tries):
        try:
            return fn(*args)
        except (requests.RequestException, RuntimeError, OSError):
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def backfill(start: str, end: str, cycles=CYCLES, workers: int = 8, out_dir: Path = OUT_DIR) -> None:
    """One gzipped CSV per day in out_dir/YYYY/YYYYMMDD.csv.gz; existing days are skipped."""
    for day in pd.date_range(start, end, freq="D", tz="UTC"):
        out = out_dir / day.strftime("%Y/%Y%m%d.csv.gz")
        if out.exists():
            continue
        frames = [fetch_cycle(day + pd.Timedelta(hours=h), workers) for h in cycles]
        frames = [f for f in frames if not f.empty]
        if not frames:
            print(f"{day:%Y-%m-%d}: no data", flush=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(out, index=False, float_format="%.3f")
        print(f"{day:%Y-%m-%d}: {sum(len(f) for f in frames)} rows", flush=True)


def load_nbm(out_dir: Path = OUT_DIR) -> pd.DataFrame:
    files = sorted(out_dir.glob("*/*.csv.gz"))
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    for c in ("cycle_utc", "valid_utc"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df


def nbm_runs(df: pd.DataFrame, available_after: pd.Timedelta = AVAILABLE_AFTER) -> pd.DataFrame:
    """6-hourly NBM steps -> hourly forecast runs for features.forecast_run_features.

    Columns: pass_key, base_utc (cycle), available_utc, valid_utc (cycle+1h ..
    cycle+48h), qpf_in, snow_in, temp_f, temp_sd_f, gust_mph, snow_level_ft.
    6-hour totals are spread evenly over their 6 hours; instantaneous fields are
    interpolated linearly between steps (held at the 6 h value before it).
    """
    keys = ["pass_key", "cycle_utc"]
    df = df[df["step_h"].isin(STEPS)]
    runs = df[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    pos = runs.reset_index().set_index(keys)["index"]
    r = pos.reindex(pd.MultiIndex.from_frame(df[keys])).to_numpy()
    s = (df["step_h"].to_numpy() // 6) - 1
    hours = np.arange(1, STEPS[-1] + 1)
    steps = np.array(STEPS)

    out = pd.DataFrame({
        "pass_key": np.repeat(runs["pass_key"].to_numpy(), len(hours)),
        "base_utc": np.repeat(runs["cycle_utc"].to_numpy(), len(hours)),
    })
    out["available_utc"] = out["base_utc"] + available_after
    out["valid_utc"] = out["base_utc"] + pd.to_timedelta(np.tile(hours, len(runs)), unit="h")
    for col in ("qpf_6h_in", "snow_6h_in", "temp_f", "temp_sd_f", "gust_mph", "snow_level_ft"):
        a = np.full((len(runs), len(steps)), np.nan)
        if col in df:
            a[r, s] = df[col].to_numpy(dtype=float)
        if col.endswith("_6h_in"):
            hourly = np.repeat(a / 6, 6, axis=1)
            col = col.replace("_6h", "")
        else:  # linear interpolation in time, row by row, NaN-preserving
            hi = np.clip(np.searchsorted(steps, hours), 0, len(steps) - 1)
            lo = np.clip(hi - 1, 0, None)
            frac = np.where(hi == lo, 0.0, (hours - steps[lo]) / 6)
            frac = np.clip(frac, 0, 1)
            with np.errstate(invalid="ignore"):
                mix = a[:, lo] * (1 - frac) + a[:, hi] * frac
            hourly = np.where(frac == 0, a[:, lo], np.where(frac == 1, a[:, hi], mix))
        out[col] = hourly.ravel()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-release", action="store_true",
                    help="download the nbm-data release into data/raw/nbm instead")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--cycles", nargs="*", type=int, default=list(CYCLES))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.fetch_release:
        from passcast.weather import fetch_release
        fetch_release(OUT_DIR.parent, tag="nbm-data")
        return
    if not (a.start and a.end):
        ap.error("--start and --end are required")
    backfill(a.start, a.end, a.cycles, a.workers)


if __name__ == "__main__":
    main()
