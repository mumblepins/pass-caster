"""Feature engineering: hourly weather -> model features per pass per hour."""

from __future__ import annotations

import pandas as pd

ROLL_WINDOWS = (3, 6, 12, 24, 48)


def build_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Weather columns from weather.py -> features aligned to time_utc.

    Uses both recent (past) and upcoming (future) weather. During training the
    "future" columns come from the archive/historical forecast; at prediction
    time they come from the live forecast, so the model sees the same shape.
    """
    out = []
    for key, g in weather.sort_values("time_utc").groupby("pass_key"):
        g = g.set_index("time_utc").copy()
        f = pd.DataFrame(index=g.index)
        f["temp_f"] = g["temperature_2m"]
        f["dewpoint_f"] = g["dew_point_2m"]
        f["wind_mph"] = g["wind_speed_10m"]
        f["gust_mph"] = g["wind_gusts_10m"]
        f["near_freezing"] = g["temperature_2m"].between(28, 36).astype(int)
        if "freezing_level_height" in g:
            f["freezing_level_m"] = g["freezing_level_height"]

        for w in ROLL_WINDOWS:
            # past accumulation (ending now)
            f[f"snow_past_{w}h"] = g["snowfall"].rolling(w, min_periods=1).sum()
            f[f"precip_past_{w}h"] = g["precipitation"].rolling(w, min_periods=1).sum()
            # upcoming accumulation (next w hours)
            f[f"snow_next_{w}h"] = g["snowfall"][::-1].rolling(w, min_periods=1).sum()[::-1].shift(-1)
            f[f"precip_next_{w}h"] = g["precipitation"][::-1].rolling(w, min_periods=1).sum()[::-1].shift(-1)
        f["temp_min_next_24h"] = g["temperature_2m"][::-1].rolling(24, min_periods=1).min()[::-1].shift(-1)

        local = f.index.tz_convert("America/Los_Angeles")
        f["hour_local"] = local.hour
        f["dow"] = local.dayofweek
        f["month"] = local.month
        f["pass_key"] = key
        out.append(f)
    return pd.concat(out).reset_index()


def season_of(ts: pd.Series) -> pd.Series:
    """Winter season label, e.g. Dec 2025 and Feb 2026 are both '2025-26'."""
    local = ts.dt.tz_convert("America/Los_Angeles")
    start = local.dt.year.where(local.dt.month >= 7, local.dt.year - 1)
    return start.astype(str) + "-" + ((start + 1) % 100).astype(str).str.zfill(2)
