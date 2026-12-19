import pandas as pd

from passcast.labels import parse_report
from passcast.passconditions import parse_transitions

# Copied from passconditions.com/pass/snoqualmie-pass, Dec 19 2026.
PAGE = """<section aria-labelledby="transitions-heading"><div class="section-label"><h2 id="transitions-heading">Recent status transitions</h2><span>30</span></div><div class="transition-list"><article><time>Dec 19, 2026, 3:30 AM UTC</time><strong>advisory → chains</strong><span>Compact snow and ice · Eastbound: Chains required on all vehicles except all wheel drive, Oversize Vehicles Prohibited. · Westbound: Chains required on all vehicles except all wheel drive, Oversize Vehicles Prohibited. · Travel advisory active</span></article><article><time>Dec 18, 2026, 2:40 PM UTC</time><strong>advisory → open</strong><span>Bare and wet with slush in places · Eastbound: No restrictions · Westbound: No restrictions · Travel advisory active</span></article></div></section>"""


def test_parse_transitions():
    rows = parse_transitions(PAGE)
    assert len(rows) == 2
    r = rows[0]
    assert r["observed_utc"] == pd.Timestamp("2026-12-19 03:30", tz="UTC")
    assert (r["pc_from"], r["pc_to"]) == ("advisory", "chains")
    assert r["road_condition"] == "Compact snow and ice"
    assert r["restriction2_dir"] == "Westbound" and r["travel_advisory_active"]
    assert parse_report(r["restriction1_text"], r["restriction2_text"], r["road_condition"]).level == 4
    assert rows[1]["observed_utc"].hour == 14
    assert parse_report(rows[1]["restriction1_text"], rows[1]["restriction2_text"]).level == 0


def test_transitions_hold_until_next_change():
    from passcast.passconditions import transitions_hourly
    t = pd.to_datetime(["2026-12-18 00:10", "2026-12-18 05:20"], utc=True)
    df = pd.DataFrame({"observed_utc": t, "pass_key": "white", "level": [3.0, 0.0],
                       "scraped_utc": pd.Timestamp("2026-12-18 08:00", tz="UTC")})
    h = transitions_hourly(df)
    assert h["level"].tolist() == [3, 3, 3, 3, 3, 3, 0, 0, 0]   # 00:00 .. 08:00
