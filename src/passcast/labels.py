"""Turn WSDOT restriction text into ordinal levels, and build forward-looking labels.

Levels:
  0 none, 1 traction advised, 2 traction required, 3 chains >10,000 GVW,
  4 chains except AWD, 5 chains all vehicles, 6 closed
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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

# Checked in order, most severe first. Real examples (WSDOT, Dec 2026):
#   "No restrictions"
#   "Traction Tires Advised, Oversize Vehicles Prohibited."
#   "Traction Tires Required, Chains required on Vehicles over 10,000 gross vehicle weight.  Oversize Vehicles Prohibited."
#   "Chains required on all vehicles except all wheel drive, Oversize Vehicles Prohibited."
#   "Closed for the season"
_PATTERNS: list[tuple[int, re.Pattern]] = [
    (6, re.compile(r"\bclosed\b|\bclosure\b", re.I)),
    (4, re.compile(r"chains?\s+(are\s+)?required\s+on\s+all\s+vehicles\s+except\s+(all[\s-]*wheel|awd|four[\s-]*wheel|4wd)", re.I)),
    (5, re.compile(r"chains?\s+(are\s+)?required\s+on\s+all\s+vehicles", re.I)),
    (3, re.compile(r"chains?\s+(are\s+)?required\s+on\s+(vehicles\s+over\s+10,?000|commercial|trucks|heavy)", re.I)),
    (2, re.compile(r"traction\s+tires?\s+(are\s+)?required", re.I)),
    (1, re.compile(r"traction\s+tires?\s+(are\s+)?advised", re.I)),
]

# Closed for the winter, or WSDOT has stopped reporting for the season: these
# rows carry no information about weather restrictions, so they get no label.
_SEASONAL = re.compile(
    r"closed\s+for\s+the\s+(season|winter)|reports\s+have\s+ended\s+for\s+(this|the)\s+season", re.I)
# "Closed" that doesn't close the road to ordinary traffic.
_NOT_A_CLOSURE = re.compile(
    r"closed\s+to\s+(oversize|commercial|trucks|vehicles\s+over)|"
    r"\b(rest\s+area|ramp|sno-?park|lane|shoulder|parking)s?\b[^.]*\bclosed\b|"
    r"\b(will|may|could)\s+(be\s+)?clos", re.I)
# A sentence in road_condition saying the highway is closed right now, e.g.
# "US 12 White Pass is currently closed from the summit (Milepost 151) and ... due to a collision."
_CLOSED_NOW = re.compile(
    r"\b(is|are|remains?|has\s+been|have\s+been)\s+(now\s+|currently\s+|temporarily\s+)?closed\b|"
    r"\bclosed\s+(in\s+both\s+directions|eastbound|westbound|northbound|southbound|between|from|at\s+milepost)\b",
    re.I)
_CAUSES = [
    ("collision", re.compile(r"collision|crash|spin[\s-]*outs?|jack[\s-]*knif|disabled|incident", re.I)),
    ("avalanche", re.compile(r"avalanche", re.I)),
    ("weather", re.compile(r"snow|weather|visibility|white[\s-]*out|ice|icy|wind|trees?\s+(down|fall)|conditions", re.I)),
]


def is_seasonal(*texts: str | None) -> bool:
    """True if any text says the pass is closed for the season or not being reported."""
    return any(t and _SEASONAL.search(str(t)) for t in texts)


def parse_restriction(text: str | None) -> int:
    """Return the restriction level (0-6) for one WSDOT restriction string.

    Seasonal closures return 0 here; use is_seasonal / parse_report to exclude them.
    """
    if not text:
        return 0
    t = str(text)
    for level, pat in _PATTERNS:
        if level == 6 and (_SEASONAL.search(t) or _NOT_A_CLOSURE.search(t)):
            continue
        if pat.search(t):
            return level
    return 0


def closure_cause(text: str) -> str:
    for cause, pat in _CAUSES:
        if pat.search(text):
            return cause
    return "other"


def closure_in_conditions(text: str | None) -> str | None:
    """If free text (road_condition) says the highway is closed now, return the
    cause ('collision', 'avalanche', 'weather', 'other'); otherwise None."""
    if not text:
        return None
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", str(text)):
        if _CLOSED_NOW.search(sentence) and not _SEASONAL.search(sentence) \
                and not _NOT_A_CLOSURE.search(sentence):
            return closure_cause(sentence)
    return None


@dataclass
class Report:
    level1: int | None
    level2: int | None
    level: int | None        # worst of both directions and road_condition; None if seasonal
    seasonal: bool
    closure_cause: str | None


def parse_report(r1: str | None, r2: str | None, road_condition: str | None = None) -> Report:
    """Levels for one pass report: both restriction directions plus closures that
    only appear in the road_condition text."""
    if is_seasonal(r1, r2, road_condition):
        return Report(None, None, None, True, None)
    l1, l2 = parse_restriction(r1), parse_restriction(r2)
    cause = None
    for t, lv in ((r1, l1), (r2, l2)):
        if lv == 6:
            cause = closure_cause(str(t))
    road_cause = closure_in_conditions(road_condition)
    level = max(l1, l2)
    if road_cause:
        level, cause = 6, cause or road_cause
    return Report(l1, l2, level, False, cause)


def worst_level(*texts: str | None) -> int:
    """Worst level across both travel directions."""
    return max(parse_restriction(t) for t in texts)


def load_pass_log(path=None) -> pd.DataFrame:
    """Read the pass log and re-derive levels from the stored text, so pattern
    fixes here apply to all history. Times are parsed as UTC."""
    from passcast.log_passes import LOG_PATH
    df = pd.read_csv(path or LOG_PATH)
    for c in ("observed_utc", "wsdot_updated_utc"):
        df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    road = df["road_condition"] if "road_condition" in df else pd.Series(None, index=df.index)
    reps = [parse_report(a, b, c) for a, b, c in zip(df["restriction1_text"], df["restriction2_text"], road)]
    for field in ("level1", "level2", "level", "seasonal", "closure_cause"):
        df[field] = [getattr(r, field) for r in reps]
    for field in ("level1", "level2", "level"):
        df[field] = df[field].astype("Float64")
    return df


def hourly_levels(log: pd.DataFrame, ffill_limit: int | None = 6) -> pd.DataFrame:
    """Resample the polled pass log to one row per pass per hour (UTC).

    Expects columns: pass_key, observed_utc (datetime64[ns, UTC]), level.
    Uses the worst level seen in each hour, forward-filling gaps of up to
    `ffill_limit` hours (None = until the next record, for change-only data).
    Rows without a level (seasonal closures) are dropped first.
    """
    out = []
    for key, g in log.dropna(subset=["level"]).groupby("pass_key"):
        r = g.set_index("observed_utc")["level"].sort_index().resample("1h")
        # The state at the start of each hour is the last record before it, so an
        # hour where the level dropped still counts the level it dropped from.
        carried_in = r.last().ffill(limit=ffill_limit).shift(1)
        s = pd.concat([r.max(), carried_in], axis=1).max(axis=1)
        s = s.where(r.max().notna() | carried_in.notna())
        out.append(s.rename("level").to_frame().assign(pass_key=key))
    return pd.concat(out).reset_index().rename(columns={"observed_utc": "time_utc"})


def forward_max(hourly: pd.DataFrame, horizon_h: int) -> pd.Series:
    """For each row, the max level from time_utc to time_utc + horizon_h.

    Row t's level covers t .. t+1 (the state carried in plus changes during the
    hour), so the window is rows t .. t+h-1. That includes the state at t:
    "restricted at any time in the next h hours" is true if it is restricted now.
    """
    parts = []
    for _, g in hourly.groupby("pass_key"):
        s = g.sort_values("time_utc")["level"]
        parts.append(s[::-1].rolling(horizon_h, min_periods=1).max()[::-1])
    return pd.concat(parts).reindex(hourly.index)


def add_targets(hourly: pd.DataFrame, horizons=(6, 12, 24, 48), thresholds=(2, 4, 6)) -> pd.DataFrame:
    """Add binary columns like y_24h_ge2 = traction tires required (or worse) within 24h."""
    df = hourly.copy()
    for h in horizons:
        fm = forward_max(df, h)
        for th in thresholds:
            df[f"y_{h}h_ge{th}"] = (fm >= th).astype("float").where(fm.notna())
    return df
