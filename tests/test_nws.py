import pandas as pd

from passcast.nws import grid_to_rows, last_saved, parse_interval


def test_parse_interval():
    assert parse_interval("2026-12-18T12:00:00+00:00/PT6H") == (pd.Timestamp("2026-12-18 12:00", tz="UTC"), 6)
    assert parse_interval("2026-12-18T12:00:00+00:00/P1DT2H")[1] == 26


def test_grid_to_rows_spreads_accumulations():
    props = {
        "updateTime": "2026-12-18T18:26:08+00:00",
        "temperature": {"values": [{"validTime": "2026-12-18T12:00:00+00:00/PT3H", "value": 0}]},
        "snowfallAmount": {"values": [{"validTime": "2026-12-18T12:00:00+00:00/PT6H", "value": 25.4 * 6}]},
        "hazards": {"values": [{"validTime": "2026-12-18T12:00:00+00:00/P2D",
                                "value": [{"phenomenon": "WS", "significance": "W"}]}]},
        "weather": {"values": [{"validTime": "2026-12-18T12:00:00+00:00/PT3H",
                                "value": [{"coverage": "likely", "weather": "snow", "intensity": "light"}]}]},
    }
    df = grid_to_rows(props, "snoqualmie", pd.Timestamp("2026-12-18 12:20", tz="UTC"))
    assert df["lead_h"].iloc[0] == 0 and len(df) == 73
    assert df["snow_in"].iloc[:6].round(6).tolist() == [1.0] * 6 and pd.isna(df["snow_in"].iloc[6])
    assert df["temp_f"].iloc[0] == 32 and pd.isna(df["temp_f"].iloc[3])
    assert df["hazards"].iloc[0] == "WS.W"
    assert df["weather"].iloc[0] == "likely|snow|light"


def test_last_saved(tmp_path):
    assert last_saved(tmp_path) is None
    (tmp_path / "2026/12/19").mkdir(parents=True)
    (tmp_path / "2026/12/19/0645.csv.gz").write_bytes(b"")
    assert last_saved(tmp_path) == pd.Timestamp("2026-12-19 06:45", tz="UTC")
