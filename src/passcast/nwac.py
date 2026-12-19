"""Load NWAC (Northwest Avalanche Center) weather station CSVs.

NWAC runs stations at the passes with hourly temperature, precipitation and
snow depth going back years: ground truth at pass level, which the gridded
models (Open-Meteo, NBM) only approximate. The download page is behind a bot
check, so the CSVs are downloaded by hand from each station's Download tab
(https://nwac.us/weather/stations/<station>?range=csv: datalogger, year, Imperial)
into data/raw/nwac/, keeping NWAC's file names: <station>-<datalogger>-<year>.csv.

The header says "Time (PST)", but the times are Pacific local time WITH daylight
saving (23-row March day, 01:00 repeated in November); they are converted to UTC.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

NWAC_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "nwac"
LOCAL_TZ = "America/Los_Angeles"

# NWAC datalogger id -> (pass_key, datalogger name, max plausible snow depth in, primary)
# One primary datalogger per pass feeds the per-pass weather; others load only
# with load_nwac(all_loggers=True).
DATALOGGERS = {
    21: ("snoqualmie", "Snoqualmie Pass", 180, True),
    13: ("stevens", "Stevens Pass - WSDOT Schmidt Haus", 240, True),
    48: ("blewett", "Blewett Pass", 100, True),
    # White Pass Upper, ~5800 ft: 1300 ft above the US-12 summit, so colder and
    # snowier than the road. The only White Pass logger with precip and depth.
    39: ("white", "White Pass Upper", 200, True),
    37: ("white", "White Pass (temperature/RH only, gaps 2018-20)", 0, False),
}
# Station elevations (ft), for adjusting to pass elevation in features. Only
# where known; the other stations sit at about their pass elevation (TODO: confirm
# on the station pages).
STATION_ELEVATION_FT = {39: 5800}
TEMP_RANGE_F = (-25, 100)
# A failing thermistor (White Pass Upper, Oct 18 - Nov 12 2026) swings between
# normal and -150 F within a day, so its "normal" readings can't be trusted
# either: any reading below this blanks that day and the days either side.
TEMP_FAILURE_F = -35

COLUMNS = {
    "air_temp": "temp_f",
    "relative_humidity": "rh_pct",
    "precip_accum_one_hour": "precip_in",
    "snow_depth": "snow_depth_in",
    "pressure": "pressure_mb",
}
# NWAC's own snow_depth_24h is unusable (-458 .. +571 in); new_snow_24h_in is
# derived from the cleaned depth instead (see clean).

_NAME = re.compile(r"^(?P<station>.+)-(?P<logger>\d+)-(?P<year>\d{4})\.csv$")


def to_utc(local: pd.Series) -> pd.Series:
    """Pacific wall-clock times (file order) -> UTC. The first of a repeated
    fall-back hour is PDT, the second PST; spring-forward gaps can't occur."""
    t = pd.to_datetime(local)
    first = ~t.duplicated(keep="first")
    return (pd.Series(pd.DatetimeIndex(t).tz_localize(LOCAL_TZ, ambiguous=first.to_numpy(),
                                                     nonexistent="NaT"), index=t.index)
            .dt.tz_convert("UTC"))


def read_file(path: Path) -> pd.DataFrame:
    m = _NAME.match(path.name)
    if not m or int(m["logger"]) not in DATALOGGERS:
        raise ValueError(f"unrecognized NWAC file name: {path.name}")
    pass_key = DATALOGGERS[int(m["logger"])][0]
    d = pd.read_csv(path)
    if d.empty or len(d.columns) < 2:
        return pd.DataFrame()
    d.columns = [re.sub(r"\s*\(.*\)$", "", c).strip() for c in d.columns]
    out = pd.DataFrame({"time_utc": to_utc(d["Time"])})
    for src, col in COLUMNS.items():
        out[col] = pd.to_numeric(d[src], errors="coerce") if src in d else np.nan
    out.insert(1, "pass_key", pass_key)
    out.insert(2, "datalogger", int(m["logger"]))
    return out.dropna(subset=["time_utc"])


def _despike(s: pd.Series, window: int, tol: float) -> pd.Series:
    """NaN where a value is more than tol from the centered rolling median."""
    med = s.rolling(window, center=True, min_periods=3).median()
    return s.where((s - med).abs() <= tol)


def clean(g: pd.DataFrame, max_depth_in: float) -> pd.DataFrame:
    """QC one datalogger's hourly record (indexed on a complete hourly grid).

    Temperature: days around an impossible reading (< TEMP_FAILURE_F) blanked;
    range check; then spikes > 15 F from the 5 h median or > 20 F from the
    25 h median (runs of bad readings next to gaps).
    Snow depth: small negatives -> 0; outside 0..max_depth_in (the sensor's
    error readings, e.g. 279 in at Stevens, 141.5 in at Blewett) and spikes
    > 6 in from the 7 h median (or > 15 in from the 25 h median) -> NaN.
    new_snow_24h_in: rise of the 3 h-median depth over its 24 h minimum, so
    settling and melt don't count as negative snow.
    """
    g = g.copy()
    t = g["temp_f"]
    day = t.index.normalize()
    failed = pd.DatetimeIndex(day[t.to_numpy() < TEMP_FAILURE_F].unique())
    if len(failed):
        near = failed.union(failed - pd.Timedelta(days=1)).union(failed + pd.Timedelta(days=1))
        t = t.mask(day.isin(near))
    t = t.where(t.between(*TEMP_RANGE_F))
    g["temp_f"] = _despike(_despike(t, 5, 15), 25, 20)
    g.loc[g["precip_in"] < 0, "precip_in"] = np.nan
    d = g["snow_depth_in"].mask(g["snow_depth_in"].between(-3, 0), 0.0)
    d = d.where(d.between(0, max_depth_in))
    d = _despike(_despike(_despike(d, 7, 6), 7, 6), 25, 15)  # last pass: clusters between gaps
    g["snow_depth_in"] = d
    smooth = d.rolling(3, center=True, min_periods=2).median()
    g["new_snow_24h_in"] = (smooth - smooth.rolling(24, min_periods=12).min()).clip(lower=0)
    return g


def load_nwac(nwac_dir: Path = NWAC_DIR, all_loggers: bool = False) -> pd.DataFrame:
    """NWAC CSVs -> cleaned hourly frame: time_utc, pass_key, datalogger,
    temp_f, rh_pct, precip_in, snow_depth_in, pressure_mb, new_snow_24h_in.
    Hours missing from the files are present as NaN rows. By default only each
    pass's primary datalogger, so there is one row per pass-hour."""
    paths = sorted(nwac_dir.glob("*.csv"))
    if not all_loggers:
        paths = [p for p in paths if (m := _NAME.match(p.name)) and DATALOGGERS.get(int(m["logger"]), (0, 0, 0, False))[3]]
    frames = [f for f in (read_file(p) for p in paths) if not f.empty]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["datalogger", "time_utc"], keep="last")
    out = []
    for logger, g in df.groupby("datalogger"):
        key, _, max_depth, _ = DATALOGGERS[logger]
        g = g.set_index("time_utc").sort_index()
        g = g.reindex(pd.date_range(g.index[0], g.index[-1], freq="1h", name="time_utc"))
        g["pass_key"], g["datalogger"] = key, logger
        out.append(clean(g, max_depth).reset_index())
    return pd.concat(out, ignore_index=True).sort_values(["pass_key", "time_utc"]).reset_index(drop=True)
