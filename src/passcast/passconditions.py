"""Backfill restriction history from PassConditions.com's public pass pages.

Each pass page lists its most recent ~30 "status transitions", with the time and
WSDOT's exact wording, e.g.

    Dec 19, 2026, 3:30 AM UTC   advisory -> chains
    Compact snow and ice · Eastbound: Chains required on all vehicles except all
    wheel drive, ... · Westbound: ... · Travel advisory active

Only the last ~30 are shown, so run this now and then; rows are merged into
data/raw/passconditions_transitions.csv (committed: it can't be re-fetched later).

Caveats:
- Transitions are only recorded when PassConditions' own category changes
  (open / advisory / chains / closed), so e.g. 3 -> 4 (both "chains") is missed.
  Levels are re-derived from the wording with labels.parse_report.
- robots.txt disallows /api/; this reads only the public HTML pages, slowly.

    uv run python -m passcast.passconditions
"""

from __future__ import annotations

import html
import re
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://passconditions.com"
USER_AGENT = "pass-caster/0.1 (personal research project; github.com/mumblepins/pass-caster)"
OUT_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "passconditions_transitions.csv"

# PassConditions slug -> our pass key (WSDOT passes that are open in winter)
SLUGS = {
    "snoqualmie-pass": "snoqualmie",
    "stevens-pass": "stevens",
    "white-pass": "white",
    "blewett-pass": "blewett",
    "manastash-ridge": "manastash_ridge",
    "satus-pass": "satus",
    "loup-loup-pass": "loup_loup",
    "sherman-pass": "sherman",
    "wauconda-pass": "wauconda",
    "disautel-pass": "disautel",
}

COLUMNS = [
    "observed_utc", "pass_key", "pc_from", "pc_to", "road_condition",
    "restriction1_dir", "restriction1_text", "restriction2_dir", "restriction2_text",
    "travel_advisory_active", "scraped_utc",
]

_ARTICLE = re.compile(r"<article>(.*?)</article>", re.S)
_DIRECTION = re.compile(r"^(Eastbound|Westbound|Northbound|Southbound):\s*(.*)$", re.S)


def _text(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def parse_transitions(page: str) -> list[dict]:
    """Parse the 'Recent status transitions' section of a pass page."""
    i = page.find('id="transitions-heading"')
    if i < 0:
        return []
    section = page[i:page.find("</section>", i)]
    rows = []
    for art in _ARTICLE.findall(section):
        t = re.search(r"<time>(.*?)</time>", art, re.S)
        change = re.search(r"<strong>(.*?)</strong>", art, re.S)
        detail = re.search(r"<span>(.*?)</span>", art, re.S)
        if not (t and change):
            continue
        frm, _, to = _text(change.group(1)).partition("→")
        row = {
            "observed_utc": pd.to_datetime(_text(t.group(1)).replace(" UTC", ""),
                                           format="%b %d, %Y, %I:%M %p").tz_localize("UTC"),
            "pc_from": frm.strip(), "pc_to": to.strip(),
            "road_condition": None, "restriction1_dir": None, "restriction1_text": None,
            "restriction2_dir": None, "restriction2_text": None, "travel_advisory_active": False,
        }
        n = 0
        for part in _text(detail.group(1)).split(" · ") if detail else []:
            part = part.strip()
            m = _DIRECTION.match(part)
            if m and n < 2:
                n += 1
                row[f"restriction{n}_dir"], row[f"restriction{n}_text"] = m.group(1), m.group(2)
            elif part.lower() == "travel advisory active":
                row["travel_advisory_active"] = True
            elif row["road_condition"] is None and n == 0:
                row["road_condition"] = part
        rows.append(row)
    return rows


def scrape(delay_s: float = 5.0) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC")
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    out = []
    for slug, key in SLUGS.items():
        r = s.get(f"{BASE}/pass/{slug}", timeout=30)
        r.raise_for_status()
        r.encoding = "utf-8"  # the server sends no charset; requests would guess latin-1
        rows = parse_transitions(r.text)
        for row in rows:
            row.update(pass_key=key, scraped_utc=now)
        out.extend(rows)
        print(f"{key}: {len(rows)} transitions"
              + (f", back to {min(x['observed_utc'] for x in rows)}" if rows else ""), flush=True)
        time.sleep(delay_s)
    return pd.DataFrame(out, columns=COLUMNS)


def merge(new: pd.DataFrame, path: Path = OUT_PATH) -> pd.DataFrame:
    """Add new transitions to the saved file, keeping the first scrape of each."""
    if path.exists():
        old = pd.read_csv(path, parse_dates=["observed_utc", "scraped_utc"])
        new = pd.concat([old, new], ignore_index=True)
    new["observed_utc"] = pd.to_datetime(new["observed_utc"], utc=True)
    new["scraped_utc"] = pd.to_datetime(new["scraped_utc"], utc=True)
    df = (new.sort_values(["pass_key", "observed_utc", "scraped_utc"])
             .drop_duplicates(["pass_key", "observed_utc", "pc_to"], keep="first")
             .reset_index(drop=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_transitions(path: Path = OUT_PATH) -> pd.DataFrame:
    """Saved transitions with levels re-derived from the wording (labels.parse_report)."""
    from passcast.labels import parse_report
    df = pd.read_csv(path)
    df["observed_utc"] = pd.to_datetime(df["observed_utc"], utc=True)
    df["scraped_utc"] = pd.to_datetime(df["scraped_utc"], utc=True)
    reps = [parse_report(a, b, c) for a, b, c in
            zip(df["restriction1_text"], df["restriction2_text"], df["road_condition"])]
    for field in ("level", "seasonal", "closure_cause"):
        df[field] = [getattr(r, field) for r in reps]
    df["level"] = df["level"].astype("Float64")
    return df


def transitions_hourly(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hourly levels per pass: each state holds until the next transition, and
    the last one holds until the latest scrape."""
    from passcast.labels import hourly_levels
    df = load_transitions() if df is None else df
    ends = (df.sort_values("observed_utc").groupby("pass_key").tail(1)
              .assign(observed_utc=df["scraped_utc"].max()))
    return hourly_levels(pd.concat([df, ends], ignore_index=True), ffill_limit=None)


def main() -> None:
    df = merge(scrape())
    print(f"{len(df)} transitions saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
