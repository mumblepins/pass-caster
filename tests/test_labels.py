import pandas as pd

from passcast.labels import add_targets, parse_restriction
from passcast.log_passes import parse_ms_date, to_rows
from passcast.passes import match_pass, pass_key


def test_parse_restriction_ladder():
    assert parse_restriction("No restrictions") == 0
    assert parse_restriction("Traction Tires Advised, Oversize Vehicles Prohibited.") == 1
    assert parse_restriction("Traction tires required. Chains required on vehicles over 10,000 GVW.") == 3
    assert parse_restriction("Traction tires required.") == 2
    assert parse_restriction("Chains required on all vehicles except all wheel drive.") == 4
    assert parse_restriction("Chains required on all vehicles.") == 5
    assert parse_restriction("Pass Closed") == 6
    assert parse_restriction("Closed for the season") == 0
    assert parse_restriction(None) == 0


def test_match_pass():
    assert match_pass("Snoqualmie Pass I-90") == "snoqualmie"
    assert match_pass("Chinook Pass SR 410") is None


def test_pass_key_for_untracked_passes():
    assert pass_key("Snoqualmie Pass I-90") == "snoqualmie"
    assert pass_key("Manastash Ridge I-82") == "manastash_ridge"
    assert pass_key("Chinook Pass SR 410") == "chinook"
    assert pass_key("Loup Loup Pass SR 20") == "loup_loup"


def test_append_upgrades_old_header(tmp_path):
    from passcast.log_passes import FIELDS, append
    path = tmp_path / "log.csv"
    path.write_text("observed_utc,pass_key,level\n2026-12-19T00:00:00+00:00,white,3\n")
    append([{k: "" for k in FIELDS} | {"pass_key": "chinook"}], path)
    df = pd.read_csv(path)
    assert list(df.columns) == FIELDS and df["pass_key"].tolist() == ["white", "chinook"]


def test_parse_ms_date():
    assert parse_ms_date("/Date(1702900000000-0800)/").startswith("2023-12-18")


def test_to_rows_takes_worst_direction():
    payload = [{
        "MountainPassName": "Stevens Pass US 2",
        "MountainPassId": 10,
        "RestrictionOne": {"TravelDirection": "Eastbound", "RestrictionText": "Traction tires advised"},
        "RestrictionTwo": {"TravelDirection": "Westbound", "RestrictionText": "Traction tires required"},
    }]
    rows = to_rows(payload, pd.Timestamp("2026-12-18", tz="UTC").to_pydatetime())
    assert rows[0]["level"] == 2 and rows[0]["pass_key"] == "stevens"


def test_add_targets_looks_forward():
    t = pd.date_range("2026-12-18", periods=6, freq="h", tz="UTC")
    hourly = pd.DataFrame({"time_utc": t, "pass_key": "snoqualmie", "level": [0, 0, 0, 2, 0, 0]})
    df = add_targets(hourly, horizons=(2,), thresholds=(2,))
    # at hour 1 the next 2 hours are [0, 2] -> 1; at hour 3 the next 2 are [0, 0] -> 0
    assert df["y_2h_ge2"].tolist()[:4] == [0.0, 1.0, 1.0, 0.0]
