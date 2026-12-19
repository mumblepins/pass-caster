"""Feature engineering: one row per pass per hour (time_utc = "now", the issue time).

Features come in groups, identified by column prefix so they can be added,
dropped or ablated without touching the model code:

  wx_now_   weather at the issue hour
  wx_past_  recent weather ending at the issue hour (what already fell / melted)
  wx_next_  forecast weather for the hours after the issue hour
  cal_      calendar: local hour, weekday/weekend, holidays, holiday travel periods
  site_     static pass attributes (elevation, location) so one model can share
            what it learns across many passes
  nbm_      National Blend of Models forecast (nbm.py), latest run available at
            the issue hour, so lead times are real
  nws_      NWS gridded forecast (nws.py), same treatment; logged from Dec 2026,
            so only usable once there is a season of it
  state_    restriction state known at the issue hour (dataset.labels_hourly)
  obs_      NWAC station observations at the pass (nwac.py), up to and including
            the issue hour; Snoqualmie, Stevens, White and Blewett only

Past and future weather can come from different sources. At prediction time the
past comes from recent observations/analysis and the future from the live
forecast. For training, pass the archive (or historical forecast) as `past` and
the Historical Forecast API as `forecast`, so the model learns from forecasts
with realistic errors rather than from perfect hindsight. If `forecast` is None
the same frame is used for both (fine for smoke tests, optimistic for skill).

To add a feature: write it in the matching function below with the right prefix.
To add a new group: add a prefix to FEATURE_GROUPS and a function that fills it.
"""

from __future__ import annotations

import warnings
from datetime import date

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from passcast.passes import PASSES

LOCAL_TZ = "America/Los_Angeles"
PAST_WINDOWS = (3, 6, 12, 24, 48, 72)
NEXT_WINDOWS = (3, 6, 12, 24, 48)
SNOW_HOUR_IN = 0.01  # snowfall (inches/hour) that counts as "snowing"
# Open-Meteo's snowfall splits rain/snow at the (lower, smoothed) model terrain,
# so it undercounts pass snow. Precipitation while the temperature downscaled to
# pass elevation is at or below this is a second, independent snow signal.
COLD_PRECIP_F = 34.0

FEATURE_GROUPS = {
    "now": "wx_now_",
    "past": "wx_past_",
    "next": "wx_next_",
    "calendar": "cal_",
    "site": "site_",
    "nbm": "nbm_",
    "nws": "nws_",
    "obs": "obs_",
    "state": "state_",
}
LAPSE_F_PER_FT = 3.57 / 1000  # standard lapse rate, 6.5 C/km


# ---------------------------------------------------------------- weather

def _hourly(g: pd.DataFrame) -> pd.DataFrame:
    """Index by time_utc on a complete hourly grid, so rolling windows count hours."""
    g = g.set_index("time_utc").sort_index()
    g = g[~g.index.duplicated(keep="last")]
    return g.reindex(pd.date_range(g.index[0], g.index[-1], freq="1h"))


def _past(s: pd.Series, w: int, how: str) -> pd.Series:
    """Aggregate over the w hours ending at (and including) each hour."""
    return getattr(s.rolling(w, min_periods=1), how)()


def _next(s: pd.Series, w: int, how: str) -> pd.Series:
    """Aggregate over the w hours after each hour (t+1 .. t+w)."""
    return getattr(s[::-1].rolling(w, min_periods=1), how)()[::-1].shift(-1)


def _hours_since(flag: pd.Series, cap: int = 168) -> pd.Series:
    """Hours since flag was last true (0 if true now), capped."""
    idx = np.arange(len(flag))
    last = pd.Series(np.where(flag.to_numpy(), idx, np.nan), index=flag.index).ffill()
    return pd.Series(idx, index=flag.index).sub(last).fillna(cap).clip(upper=cap)


def _derived(g: pd.DataFrame, key: str) -> pd.DataFrame:
    """Columns computed from raw weather that the feature functions use."""
    g = g.copy()
    g["cold_precip"] = g["precipitation"].where(g["temperature_2m"] <= COLD_PRECIP_F, 0.0)
    if "freezing_level_height" in g:
        site = PASSES.get(key)
        elev_m = site.elevation_ft * 0.3048 if site else np.nan
        g["freezing_level_above_pass_m"] = g["freezing_level_height"] - elev_m
    return g


def now_features(g: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=g.index)
    f["wx_now_temp_f"] = g["temperature_2m"]
    f["wx_now_dewpoint_f"] = g["dew_point_2m"]
    f["wx_now_wind_mph"] = g["wind_speed_10m"]
    f["wx_now_gust_mph"] = g["wind_gusts_10m"]
    f["wx_now_snow_in"] = g["snowfall"]
    f["wx_now_near_freezing"] = g["temperature_2m"].between(28, 36).astype(int)
    if "freezing_level_height" in g:
        f["wx_now_freezing_level_m"] = g["freezing_level_height"]
        f["wx_now_freezing_level_above_pass_m"] = g["freezing_level_above_pass_m"]
    return f


def past_features(g: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=g.index)
    for w in PAST_WINDOWS:
        f[f"wx_past_snow_{w}h"] = _past(g["snowfall"], w, "sum")
        f[f"wx_past_precip_{w}h"] = _past(g["precipitation"], w, "sum")
        f[f"wx_past_cold_precip_{w}h"] = _past(g["cold_precip"], w, "sum")
    if "rain" in g:
        f["wx_past_rain_24h"] = _past(g["rain"], 24, "sum")  # rain on snow, freezing rain
    f["wx_past_temp_min_24h"] = _past(g["temperature_2m"], 24, "min")
    f["wx_past_temp_max_24h"] = _past(g["temperature_2m"], 24, "max")  # melt then refreeze
    f["wx_past_gust_max_12h"] = _past(g["wind_gusts_10m"], 12, "max")
    f["wx_past_hours_since_snow"] = _hours_since(g["snowfall"].fillna(0) >= SNOW_HOUR_IN)
    return f


def next_features(g: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=g.index)
    for w in NEXT_WINDOWS:
        f[f"wx_next_snow_{w}h"] = _next(g["snowfall"], w, "sum")
        f[f"wx_next_precip_{w}h"] = _next(g["precipitation"], w, "sum")
        f[f"wx_next_cold_precip_{w}h"] = _next(g["cold_precip"], w, "sum")
    if "rain" in g:
        f["wx_next_rain_24h"] = _next(g["rain"], 24, "sum")
    for w in (12, 24, 48):
        f[f"wx_next_temp_min_{w}h"] = _next(g["temperature_2m"], w, "min")
    f["wx_next_temp_max_24h"] = _next(g["temperature_2m"], 24, "max")
    f["wx_next_gust_max_24h"] = _next(g["wind_gusts_10m"], 24, "max")
    if "freezing_level_height" in g:
        f["wx_next_freezing_level_min_24h"] = _next(g["freezing_level_height"], 24, "min")
        f["wx_next_freezing_level_above_pass_min_24h"] = _next(g["freezing_level_above_pass_m"], 24, "min")
    return f


# ---------------------------------------------------------------- issued forecasts

# (hourly run column, aggregation, windows in hours after the issue hour)
RUN_AGGS = [
    ("snow_in", "sum", (6, 12, 24, 48)),
    ("qpf_in", "sum", (6, 12, 24, 48)),
    ("ice_in", "sum", (24,)),
    ("temp_f", "min", (12, 24, 48)),
    ("temp_f", "max", (24,)),
    ("temp_sd_f", "max", (24,)),
    ("gust_mph", "max", (24,)),
    ("pop_pct", "max", (12, 24)),
    ("snow_level_ft", "min", (24, 48)),
    ("snow_level_above_pass_ft", "min", (24, 48)),
]


def _naive(x, unit: str = "ns") -> np.ndarray:
    """tz-aware UTC times -> naive numpy datetimes."""
    return pd.DatetimeIndex(x).tz_convert(None).to_numpy().astype(f"datetime64[{unit}]")


def forecast_run_features(runs: pd.DataFrame, prefix: str, max_age_h: int = 36) -> pd.DataFrame:
    """Forecast runs -> features for every pass-hour, using only what was issued by then.

    runs: hourly rows with pass_key, base_utc (run time, on the hour),
    available_utc, valid_utc and forecast columns (see RUN_AGGS); built by
    nbm.nbm_runs or nws.nws_runs. For each hour t the latest run with
    available_utc <= t is used, and windows cover valid hours t+1 .. t+w. A
    window that runs past the end of the run covers only the hours it has
    (`<prefix>age_h` says how stale the run is). Runs older than max_age_h give NaN.
    """
    one_h = np.timedelta64(1, "h")
    out = []
    for key, g in runs.groupby("pass_key"):
        g = g.copy()
        if "snow_level_ft" in g and key in PASSES:
            g["snow_level_above_pass_ft"] = g["snow_level_ft"] - PASSES[key].elevation_ft
        bases = (g.groupby("base_utc")["available_utc"].max().sort_values()
                 .reset_index())
        base = _naive(bases["base_utc"], "h")
        avail = _naive(bases["available_utc"])
        ri = pd.Series(np.arange(len(bases)), index=bases["base_utc"]).reindex(g["base_utc"]).to_numpy()
        k = ((_naive(g["valid_utc"], "h") - _naive(g["base_utc"], "h")) / one_h).astype(int)
        H = int(k.max())

        hours = pd.date_range(bases["available_utc"].min().ceil("h"),
                              bases["base_utc"].max() + pd.Timedelta(hours=max_age_h), freq="h")
        j = np.searchsorted(avail, _naive(hours), side="right") - 1
        age = np.where(j >= 0, (_naive(hours, "h") - base[np.maximum(j, 0)]) / one_h, np.nan)
        ok = (j >= 0) & (age <= max_age_h)
        hrs, j, age = hours[ok], j[ok], age[ok].astype(int)

        f = pd.DataFrame({"time_utc": hrs, "pass_key": key, f"{prefix}age_h": age})
        for col, how, windows in RUN_AGGS:
            if col not in g or g[col].isna().all():
                continue
            a = np.full((len(bases), H + 1), np.nan)
            a[ri, k] = g[col].to_numpy(dtype=float)
            for w in windows:
                idx = age[:, None] + 1 + np.arange(w)
                vals = np.where(idx <= H, a[j[:, None], np.minimum(idx, H)], np.nan)
                n = (~np.isnan(vals)).sum(axis=1)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows -> NaN below
                    agg = {"sum": np.nansum, "min": np.nanmin, "max": np.nanmax}[how](vals, axis=1)
                name = col.removesuffix("_in").removesuffix("_ft").removesuffix("_f").removesuffix("_mph").removesuffix("_pct")
                f[f"{prefix}{name}_{how}_{w}h"] = np.where(n > 0, agg, np.nan)
        out.append(f)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["time_utc", "pass_key"])


# ---------------------------------------------------------------- station observations

def _obs_sum(s: pd.Series, w: int) -> pd.Series:
    """Sum over the w hours ending at each hour; NaN if under half are reported."""
    return s.rolling(w, min_periods=max(1, w // 2)).sum()


def obs_features(obs: pd.DataFrame, station_elevation_ft: dict[str, float] | None = None) -> pd.DataFrame:
    """NWAC hourly observations (nwac.load_nwac) -> obs_ features per pass-hour.

    Uses readings up to and including the issue hour. Temperatures are moved to
    pass elevation with the standard lapse rate where the station's elevation
    differs (White Pass Upper is ~1300 ft above the road). Gaps stay NaN, and a
    window with under half its hours reported is NaN, so the model can tell
    "no snow" from "no data".
    """
    if station_elevation_ft is None:
        from passcast.nwac import DATALOGGERS, STATION_ELEVATION_FT
        station_elevation_ft = {DATALOGGERS[d][0]: e for d, e in STATION_ELEVATION_FT.items()
                                if DATALOGGERS[d][3]}
    out = []
    for key, g in obs.groupby("pass_key"):
        g = _hourly(g)
        temp = g["temp_f"]
        if key in station_elevation_ft and key in PASSES:
            temp = temp + (station_elevation_ft[key] - PASSES[key].elevation_ft) * LAPSE_F_PER_FT
        depth = g["snow_depth_in"]
        f = pd.DataFrame(index=g.index)
        f["obs_temp_f"] = temp
        f["obs_rh_pct"] = g["rh_pct"]
        f["obs_temp_min_24h"] = temp.rolling(24, min_periods=12).min()
        f["obs_temp_max_24h"] = temp.rolling(24, min_periods=12).max()
        f["obs_hours_above_freezing_24h"] = (temp > 32).astype(float).where(temp.notna()).rolling(24, min_periods=12).sum()
        for w in (3, 6, 12, 24, 48, 72):
            f[f"obs_precip_{w}h"] = _obs_sum(g["precip_in"], w)
        cold = g["precip_in"].where(temp <= COLD_PRECIP_F, 0.0).where(temp.notna() & g["precip_in"].notna())
        f["obs_cold_precip_24h"] = _obs_sum(cold, 24)
        f["obs_snow_depth_in"] = depth
        for w in (6, 24):
            f[f"obs_depth_change_{w}h"] = depth - depth.shift(w)
        f["obs_new_snow_24h"] = g["new_snow_24h_in"]
        f["obs_new_snow_72h"] = (depth - depth.rolling(72, min_periods=36).min()).clip(lower=0)
        f.index.name = "time_utc"
        out.append(f.reset_index().assign(pass_key=key))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["time_utc", "pass_key"])


# ---------------------------------------------------------------- calendar

def holiday_dates(start: date | str, end: date | str) -> pd.DatetimeIndex:
    """US federal holidays (WA state holidays are nearly the same) plus the
    day after Thanksgiving, which is a WA state holiday and a big travel day."""
    fed = USFederalHolidayCalendar().holidays(start, end)
    thanks = fed[(fed.month == 11) & (fed.day >= 22) & (fed.day_of_week == 3)]
    return fed.union(thanks + pd.Timedelta(days=1))


def calendar_features(time_utc: pd.Series) -> pd.DataFrame:
    """Calendar features in local (Pacific) time. Traffic volume, and how hard
    WSDOT leans on restrictions, can depend on weekends and holiday travel."""
    local = pd.DatetimeIndex(time_utc).tz_convert(LOCAL_TZ)
    day = local.normalize().tz_localize(None)
    hol = holiday_dates(day.min() - pd.Timedelta(days=10), day.max() + pd.Timedelta(days=10))

    # Holiday travel periods: weekend + Monday/Friday holiday; Thanksgiving Wed-Sun;
    # winter break Dec 20 - Jan 2.
    period = set()
    for h in hol:
        if h.day_of_week == 0:      # Monday holiday -> Sat, Sun, Mon
            period.update(h - pd.Timedelta(days=d) for d in range(3))
        elif h.day_of_week == 4:    # Friday holiday -> Fri, Sat, Sun
            period.update(h + pd.Timedelta(days=d) for d in range(3))
        elif h.day_of_week == 3 and h.month == 11:  # Thanksgiving -> Wed..Sun
            period.update(h + pd.Timedelta(days=d) for d in range(-1, 4))
        period.add(h)
    winter_break = ((day.month == 12) & (day.day >= 20)) | ((day.month == 1) & (day.day <= 2))

    hol_arr = hol.to_numpy()
    pos = np.searchsorted(hol_arr, day.to_numpy())
    nxt = hol_arr[np.minimum(pos, len(hol_arr) - 1)]
    days_to = (nxt - day.to_numpy()) / np.timedelta64(1, "D")

    f = pd.DataFrame(index=time_utc.index if isinstance(time_utc, pd.Series) else None)
    f["cal_hour_local"] = local.hour
    f["cal_dow"] = local.day_of_week
    f["cal_weekend"] = (local.day_of_week >= 5).astype(int)
    f["cal_month"] = local.month
    # days since Oct 1, a smooth "how deep into winter" measure
    season_start = pd.to_datetime([f"{y if m >= 7 else y - 1}-10-01" for y, m in zip(day.year, day.month)])
    f["cal_day_of_season"] = (day - season_start).days
    f["cal_holiday"] = day.isin(hol).astype(int)
    f["cal_holiday_period"] = (day.isin(list(period)) | winter_break).astype(int)
    f["cal_days_to_holiday"] = np.clip(days_to, 0, 30)
    return f


# ---------------------------------------------------------------- assembly

def build_features(past: pd.DataFrame, forecast: pd.DataFrame | None = None,
                   runs: dict[str, pd.DataFrame] | None = None,
                   obs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hourly weather frames (from weather.py) -> one feature row per pass per hour.

    past: weather up to each hour (archive/analysis). Drives wx_now_ and wx_past_.
    forecast: weather after each hour (historical or live forecast). Drives wx_next_.
              Defaults to `past`.
    runs: issued forecasts by group name, e.g. {"nbm": nbm_runs(load_nbm())};
          adds <group>_ columns via forecast_run_features (NaN where no run).
    obs: NWAC observations (nwac.load_nwac); adds obs_ columns (NaN for passes
         without a station).
    """
    forecast = past if forecast is None else forecast
    out = []
    for key, gp in past.groupby("pass_key"):
        gp = _derived(_hourly(gp), key)
        gf = _derived(_hourly(forecast[forecast["pass_key"] == key]), key)
        f = now_features(gp).join(past_features(gp))
        f = f.join(next_features(gf).reindex(f.index))
        f.index.name = "time_utc"
        f = f.reset_index()
        f = pd.concat([f, calendar_features(f["time_utc"])], axis=1)
        f.insert(1, "pass_key", key)
        site = PASSES.get(key)
        f["site_elevation_ft"] = site.elevation_ft if site else np.nan
        f["site_lat"] = site.lat if site else np.nan
        f["site_lon"] = site.lon if site else np.nan
        out.append(f)
    feats = pd.concat(out, ignore_index=True)
    for group, r in (runs or {}).items():
        rf = forecast_run_features(r, FEATURE_GROUPS[group])
        feats = feats.merge(rf, on=["time_utc", "pass_key"], how="left")
    if obs is not None:
        feats = feats.merge(obs_features(obs), on=["time_utc", "pass_key"], how="left")
    return feats


def select_features(columns, groups=FEATURE_GROUPS) -> list[str]:
    """Feature columns belonging to the given groups (names or a dict like FEATURE_GROUPS)."""
    prefixes = tuple(FEATURE_GROUPS[g] for g in groups) if not isinstance(groups, dict) else tuple(groups.values())
    return [c for c in columns if c.startswith(prefixes)]


def season_of(ts: pd.Series) -> pd.Series:
    """Winter season label, e.g. Dec 2025 and Feb 2026 are both '2025-26'."""
    local = ts.dt.tz_convert(LOCAL_TZ)
    start = local.dt.year.where(local.dt.month >= 7, local.dt.year - 1)
    return start.astype(str) + "-" + ((start + 1) % 100).astype(str).str.zfill(2)
