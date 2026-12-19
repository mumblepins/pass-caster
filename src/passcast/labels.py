"""Turn WSDOT restriction text into ordinal levels, and build forward-looking labels.

Levels:
  0 none, 1 traction advised, 2 traction required, 3 chains >10,000 GVW,
  4 chains except AWD, 5 chains all vehicles, 6 closed
"""

from __future__ import annotations

import re

import pandas as pd

LEVEL_NAMES = {
    0: "No restrictions",
    1: "Traction tires advised",
    2: "Traction tires required",
    3: "Chains required >10,000 GVW",
    4: "Chains required except AWD",
    5: "Chains required all vehicles",
    6: "Closed",
}

# Checked in order, most severe first.
_PATTERNS: list[tuple[int, re.Pattern]] = [
    (6, re.compile(r"\b(pass|road|highway|route)?\s*(is\s+)?closed\b|\bclosure\b", re.I)),
    (4, re.compile(r"chains?\s+(are\s+)?required\s+on\s+all\s+vehicles\s+except\s+(all[\s-]wheel|awd)", re.I)),
    (5, re.compile(r"chains?\s+(are\s+)?required\s+on\s+all\s+vehicles", re.I)),
    (3, re.compile(r"chains?\s+(are\s+)?required\s+on\s+vehicles\s+over\s+10,?000", re.I)),
    (2, re.compile(r"traction\s+tires?\s+(are\s+)?required", re.I)),
    (1, re.compile(r"traction\s+tires?\s+(are\s+)?advised", re.I)),
]

# Phrases that mention "closed" without meaning the road is closed.
_NOT_CLOSED = re.compile(r"closed\s+for\s+the\s+season", re.I)


def parse_restriction(text: str | None) -> int:
    """Return the restriction level (0-6) for one WSDOT restriction string."""
    if not text:
        return 0
    t = str(text)
    for level, pat in _PATTERNS:
        if level == 6 and _NOT_CLOSED.search(t):
            # Seasonal closures (Chinook, Cayuse) aren't weather events; treat separately.
            continue
        if pat.search(t):
            return level
    return 0


def worst_level(*texts: str | None) -> int:
    """Worst level across both travel directions."""
    return max(parse_restriction(t) for t in texts)


def hourly_levels(log: pd.DataFrame) -> pd.DataFrame:
    """Resample the polled pass log to one row per pass per hour (UTC).

    Expects columns: pass_key, observed_utc (datetime64[ns, UTC]), level.
    Uses the worst level seen in each hour, forward-filling gaps of up to 6 hours.
    """
    out = []
    for key, g in log.groupby("pass_key"):
        s = (
            g.set_index("observed_utc")["level"]
            .sort_index()
            .resample("1h")
            .max()
            .ffill(limit=6)
        )
        out.append(s.rename("level").to_frame().assign(pass_key=key))
    return pd.concat(out).reset_index().rename(columns={"observed_utc": "time_utc"})


def forward_max(hourly: pd.DataFrame, horizon_h: int) -> pd.Series:
    """For each row, the max level over the NEXT `horizon_h` hours (excluding now)."""
    parts = []
    for _, g in hourly.groupby("pass_key"):
        s = g.sort_values("time_utc")["level"]
        # reverse rolling max, shifted so the window starts at t+1
        parts.append(s[::-1].rolling(horizon_h, min_periods=1).max()[::-1].shift(-1))
    return pd.concat(parts).reindex(hourly.index)


def add_targets(hourly: pd.DataFrame, horizons=(6, 12, 24, 48), thresholds=(2, 4, 6)) -> pd.DataFrame:
    """Add binary columns like y_24h_ge2 = traction tires required (or worse) within 24h."""
    df = hourly.copy()
    for h in horizons:
        fm = forward_max(df, h)
        for th in thresholds:
            df[f"y_{h}h_ge{th}"] = (fm >= th).astype("float").where(fm.notna())
    return df
