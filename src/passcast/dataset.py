"""Assemble the training table: one row per pass per hour with features and targets.

Labels come from every restriction record we have, merged into one event stream
per pass: PassConditions status changes (passconditions.py, back to late
Nov/Dec 2026 for the busy passes, Jul 31 for the quiet ones) and our own WSDOT
log (log_passes.py). Each state holds until the next record. Rows are kept
only where the state is known (from a pass's first record to the last time we
looked), and a target is NaN when its window runs past that.

The issue time of a row is the start of its hour (time_utc):
  state_   the restriction state known then (last record at or before time_utc)
  y_<h>h_ge<k>  1 if the level is k or worse at any time from time_utc to
                time_utc + h (so 1 if it already is)
Weather features are from features.build_features: past weather from the
Open-Meteo archive, wx_next_ from Open-Meteo's historical forecast, nbm_ from
NBM runs available by time_utc, obs_ from NWAC stations.

    uv run python -m passcast.dataset --start 2026-10-15
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from passcast.features import build_features
from passcast.labels import add_targets, hourly_levels, load_pass_log

OUT_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "training.parquet"
HORIZONS = (6, 12, 24, 48)
THRESHOLDS = (2, 4, 6)   # traction required (WSDOT pairs it with chains >10k GVW), chains for cars, closed


def label_events() -> pd.DataFrame:
    """All restriction records: pass_key, observed_utc, level, source; plus each
    pass's end of knowledge (the last time either source was checked)."""
    from passcast.passconditions import load_transitions
    pc = load_transitions()
    log = load_pass_log()
    ev = pd.concat([
        pc[["pass_key", "observed_utc", "level"]].assign(source="passconditions"),
        log[["pass_key", "observed_utc", "level"]].assign(source="wsdot_log"),
    ], ignore_index=True)
    ev["level"] = ev["level"].astype(float)
    ev = ev.dropna(subset=["level"]).sort_values(["pass_key", "observed_utc"], kind="stable")
    checked = max(pc["scraped_utc"].max(), log["observed_utc"].max())
    ev.attrs["checked_utc"] = checked
    return ev.reset_index(drop=True)


def labels_hourly(events: pd.DataFrame, checked_utc: pd.Timestamp) -> pd.DataFrame:
    """Hourly level per pass from the first record to checked_utc, with state_
    features and y_ targets. Targets whose window passes checked_utc are NaN."""
    ends = events.groupby("pass_key").tail(1).assign(observed_utc=checked_utc, source="end")
    hourly = hourly_levels(pd.concat([events, ends], ignore_index=True), ffill_limit=None)
    last_hour = checked_utc.floor("h")
    hourly = hourly[hourly["time_utc"] < last_hour].sort_values(["pass_key", "time_utc"]).reset_index(drop=True)
    hourly = add_targets(hourly, HORIZONS, THRESHOLDS)
    for h in HORIZONS:
        beyond = hourly["time_utc"] + pd.Timedelta(hours=h) > last_hour
        for k in THRESHOLDS:
            hourly.loc[beyond, f"y_{h}h_ge{k}"] = np.nan

    # State known at the start of each hour: the last record at or before it.
    parts = []
    for key, g in hourly.groupby("pass_key"):
        e = events[events["pass_key"] == key][["observed_utc", "level"]].rename(columns={"level": "state_level_now"})
        e["changed_utc"] = e["observed_utc"].where(e["state_level_now"].diff().ne(0))
        e["changed_utc"] = e["changed_utc"].ffill()
        m = pd.merge_asof(g, e.rename(columns={"observed_utc": "time_utc"}), on="time_utc", direction="backward")
        m["state_hours_since_change"] = ((m["time_utc"] - m["changed_utc"]) / pd.Timedelta(hours=1)).clip(upper=168)
        lvl = m["state_level_now"]
        m["state_max_level_24h"] = lvl.rolling(24, min_periods=1).max()
        m["state_max_level_72h"] = lvl.rolling(72, min_periods=1).max()
        parts.append(m.drop(columns="changed_utc"))
    out = pd.concat(parts, ignore_index=True)
    return out.dropna(subset=["state_level_now"])   # the first record's own hour has no prior state


def build_training_table(start: str, end: str | None = None) -> pd.DataFrame:
    from passcast.nbm import load_nbm, nbm_runs
    from passcast.nwac import load_nwac
    from passcast.weather import load_weather

    ev = label_events()
    labels = labels_hourly(ev, ev.attrs["checked_utc"])
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = pd.Timestamp(end, tz="UTC") if end else labels["time_utc"].max()
    labels = labels[labels["time_utc"].between(t0, t1)]
    keys = sorted(labels["pass_key"].unique())

    # Weather from a few days earlier, so past windows (up to 72 h) are filled.
    w0 = t0 - pd.Timedelta(days=4)
    past = load_weather("archive", keys)
    past = past[past["time_utc"] >= w0]
    fcst = load_weather("historical_forecast", keys)
    fcst = fcst[fcst["time_utc"] >= w0]
    nbm = load_nbm()
    nbm = nbm[(nbm["cycle_utc"] >= w0 - pd.Timedelta(days=2)) & nbm["pass_key"].isin(keys)]
    feats = build_features(past, fcst, runs={"nbm": nbm_runs(nbm)}, obs=load_nwac())
    return labels.merge(feats, on=["time_utc", "pass_key"], how="left")


def summarize(df: pd.DataFrame) -> str:
    y = [c for c in df.columns if c.startswith("y_")]
    lines = [f"{len(df):,} rows, {df['pass_key'].nunique()} passes, "
             f"{df['time_utc'].min():%Y-%m-%d %H}z .. {df['time_utc'].max():%Y-%m-%d %H}z, {df.shape[1]} columns"]
    per = df.groupby("pass_key").agg(hours=("time_utc", "size"), start=("time_utc", "min"),
                                     max_level=("level", "max"))
    for t in ("y_24h_ge2", "y_24h_ge4", "y_24h_ge6"):
        per[t] = df.groupby("pass_key")[t].mean().round(3)
    lines.append(per.to_string())
    pos = df[y].sum().astype(int)
    lines.append("positives (rows): " + ", ".join(f"{c}={pos[c]}" for c in y))
    missing = df.filter(regex="^(wx_|nbm_|obs_)").isna().mean().groupby(lambda c: c.split("_")[0]).mean()
    lines.append("feature NaN rate by source: " + ", ".join(f"{k}={v:.2f}" for k, v in missing.items()))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-07-31")
    ap.add_argument("--end")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    a = ap.parse_args()
    df = build_training_table(a.start, a.end)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(summarize(df))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
