import numpy as np
import pandas as pd

from passcast.nwac import clean, read_file, to_utc


def test_to_utc_handles_daylight_saving():
    # fall back: 01:00 appears twice (PDT then PST); spring forward: no 02:00
    local = pd.Series(["2024-11-03 00:00", "2024-11-03 01:00", "2024-11-03 01:00", "2024-11-03 02:00",
                       "2024-03-10 01:00", "2024-03-10 03:00", "2024-01-15 12:00"])
    utc = to_utc(local).dt.strftime("%m-%d %H:%M").tolist()
    assert utc == ["11-03 07:00", "11-03 08:00", "11-03 09:00", "11-03 10:00",
                   "03-10 09:00", "03-10 10:00", "01-15 20:00"]


def test_clean_removes_spikes_and_derives_new_snow():
    t = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    depth = np.r_[np.full(24, 50.0), np.linspace(50, 62, 12), np.full(12, 62.0)]
    depth[5] = 279.0              # sensor error value
    depth[30] = 120.0             # spike within range
    temp = np.full(48, 30.0)
    temp[10] = 454.8
    g = pd.DataFrame({"temp_f": temp, "precip_in": 0.0, "snow_depth_in": depth}, index=t)
    c = clean(g, max_depth_in=240)
    assert np.isnan(c["snow_depth_in"].iloc[5]) and np.isnan(c["snow_depth_in"].iloc[30])
    assert np.isnan(c["temp_f"].iloc[10]) and c["temp_f"].iloc[11] == 30.0
    assert c["new_snow_24h_in"].iloc[20] == 0
    assert abs(c["new_snow_24h_in"].iloc[-1] - 12) < 0.5


def test_read_file_parses_name_and_units(tmp_path):
    p = tmp_path / "stevens-pass-schmidt-haus-13-2024.csv"
    p.write_text("Time (PST),air_temp (°F),precip_accum_one_hour (in),snow_depth (in),snow_depth_24h (in)\n"
                 "2024-01-15 12:00,28.5,0.04,70.1,3.2\n")
    d = read_file(p)
    assert d.loc[0, "pass_key"] == "stevens" and d.loc[0, "datalogger"] == 13
    assert d.loc[0, "temp_f"] == 28.5 and d.loc[0, "snow_depth_in"] == 70.1
    assert "new_snow_24h_in" not in d          # NWAC's own 24 h column is ignored
    assert np.isnan(d.loc[0, "rh_pct"])


def test_clean_blanks_days_around_sensor_failure():
    t = pd.date_range("2026-10-20", periods=24 * 5, freq="h", tz="UTC")
    temp = np.full(len(t), 30.0)
    temp[24 * 2 + 5] = -150.0           # one impossible reading on day 3
    g = pd.DataFrame({"temp_f": temp, "precip_in": 0.0, "snow_depth_in": 10.0}, index=t)
    c = clean(g, max_depth_in=100)["temp_f"]
    assert c.iloc[:24].notna().all() and c.iloc[-24:].notna().all()
    assert c.iloc[24:24 * 4].isna().all()   # days 2-4 blanked
