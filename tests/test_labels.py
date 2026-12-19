import pandas as pd

from passcast.labels import add_targets, closure_in_conditions, load_pass_log, parse_report, parse_restriction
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


# Strings copied from the live WSDOT API, Dec 2026.
REAL_RESTRICTIONS = {
    "No restrictions": 0,
    "Traction Tires Advised, Oversize Vehicles Prohibited.": 1,
    "Traction Tires Required, Chains required on Vehicles over 10,000 gross vehicle weight.  Oversize Vehicles Prohibited.": 3,
    "Chains required on all vehicles except all wheel drive, Oversize Vehicles Prohibited.": 4,
}
WHITE_CLOSED = (
    "Compact Snow and ice.\r\n\r\nUS 12 White Pass is currently closed from the summit (Milepost 151) "
    "and Oak Creek feeding station (Milepost 183) due to a collision. Currently, there is no estimated "
    "time of reopening, and no detour is available."
)
CHINOOK = ("SR 410 Chinook Pass is closed for the season due to adverse conditions and avalanche risk. "
           "Eastbound closure is at milepost 57, Crystal Mountain Boulevard, 12 miles west of the summit.")
NCH = ("SR 20 North Cascades Highway is closed for the winter from the Ross Dam trailhead at milepost 134, "
       "across Washington and Rainy passes, to the Silver Star Gate at Milepost 171, 21 miles west of Winthrop. ")
TIGER = ("Reports have ended for this season. Traditionally weather and road conditions are reported from "
         "November 1 to April 1.")


def test_real_restriction_strings():
    for text, level in REAL_RESTRICTIONS.items():
        assert parse_restriction(text) == level, text


def test_not_closures():
    assert parse_restriction("Closed to oversize vehicles.") == 0
    assert closure_in_conditions("Bare and wet. The westbound rest area is closed.") is None
    assert closure_in_conditions("The pass will be closed tonight for avalanche control.") is None
    assert closure_in_conditions("Compact snow and ice. ") is None


def test_closure_in_road_condition():
    assert closure_in_conditions(WHITE_CLOSED) == "collision"
    assert closure_in_conditions("I-90 is closed in both directions due to spin outs and heavy snow.") == "collision"
    assert closure_in_conditions("The pass is closed eastbound for avalanche control.") == "avalanche"
    r = parse_report(*[list(REAL_RESTRICTIONS)[2]] * 2, WHITE_CLOSED)
    assert (r.level1, r.level, r.seasonal, r.closure_cause) == (3, 6, False, "collision")


def test_seasonal_reports_have_no_level():
    for r1, road in [("Closed for the season", CHINOOK), ("Closed for the season", NCH), ("No restrictions", TIGER)]:
        r = parse_report(r1, r1, road)
        assert r.seasonal and r.level is None


def test_load_pass_log_relabels(tmp_path):
    path = tmp_path / "log.csv"
    pd.DataFrame({
        "observed_utc": ["2026-12-19T02:15:16.500235+00:00"] * 2,
        "wsdot_updated_utc": ["2026-12-19T01:49:27.490000+00:00", None],
        "pass_key": ["white", "chinook"],
        "restriction1_text": [list(REAL_RESTRICTIONS)[2], "Closed for the season"],
        "restriction2_text": [list(REAL_RESTRICTIONS)[2], "Closed for the season"],
        "road_condition": [WHITE_CLOSED, CHINOOK],
        "level": [3, 0],
    }).to_csv(path, index=False)
    df = load_pass_log(path)
    assert df["level"].iloc[0] == 6 and pd.isna(df["level"].iloc[1])
    assert df["observed_utc"].dt.tz is not None


def test_match_pass():
    assert match_pass("Snoqualmie Pass I-90") == "snoqualmie"
    assert match_pass("Chinook Pass SR 410") == "chinook"
    assert match_pass("Some New Pass SR 999") is None


def test_pass_key_for_untracked_passes():
    assert pass_key("Snoqualmie Pass I-90") == "snoqualmie"
    assert pass_key("renamed by WSDOT", 12) == "white"
    assert pass_key("Some New Pass SR 999", 99) == "some_new"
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
    # window is rows t .. t+1 (time t to t+2): hour 1 sees [0, 0]; hour 2 sees [0, 2];
    # hour 3 is itself level 2; hour 4 sees [0, 0]
    assert df["y_2h_ge2"].tolist()[:5] == [0.0, 0.0, 1.0, 1.0, 0.0]
