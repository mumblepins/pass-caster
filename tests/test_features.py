import numpy as np
import pandas as pd

from passcast.features import build_features, calendar_features, select_features


def _weather(hours=96, key="snoqualmie", snow_at=(50,)):
    t = pd.date_range("2026-12-18", periods=hours, freq="h", tz="UTC")
    snow = np.zeros(hours)
    snow[list(snow_at)] = 1.0
    return pd.DataFrame({
        "time_utc": t, "pass_key": key, "temperature_2m": 30.0, "dew_point_2m": 28.0,
        "precipitation": snow / 10, "rain": 0.0, "snowfall": snow,
        "wind_speed_10m": 5.0, "wind_gusts_10m": 10.0,
    })


def test_past_and_next_windows():
    f = build_features(_weather()).set_index("time_utc")
    t = pd.Timestamp("2026-12-18", tz="UTC")
    snow_hour = t + pd.Timedelta(hours=50)
    assert f.loc[snow_hour - pd.Timedelta(hours=1), "wx_next_snow_3h"] == 1.0
    assert f.loc[snow_hour, "wx_next_snow_3h"] == 0.0           # next excludes now
    assert f.loc[snow_hour, "wx_past_snow_3h"] == 1.0           # past includes now
    assert f.loc[snow_hour + pd.Timedelta(hours=5), "wx_past_hours_since_snow"] == 5
    assert f.loc[snow_hour, "wx_past_cold_precip_3h"] == 0.1    # 30F counts as cold


def test_forecast_frame_drives_next_features():
    past = _weather(snow_at=())
    fcst = _weather(snow_at=(50,))
    f = build_features(past, fcst).set_index("time_utc")
    assert f["wx_past_snow_72h"].max() == 0
    assert f["wx_next_snow_48h"].max() == 1.0


def test_calendar_holidays_and_weekends():
    # times at 20:00 UTC = noon Pacific
    days = ["2027-01-18", "2027-01-16", "2026-11-27", "2026-12-23", "2027-02-03"]
    t = pd.Series(pd.to_datetime([d + " 20:00" for d in days], utc=True))
    c = calendar_features(t)
    assert c["cal_holiday"].tolist() == [1, 0, 1, 0, 0]          # MLK Day, -, day after Thanksgiving
    assert c["cal_holiday_period"].tolist() == [1, 1, 1, 1, 0]   # MLK weekend, winter break
    assert c["cal_weekend"].tolist() == [0, 1, 0, 0, 0]
    assert c["cal_days_to_holiday"].iloc[1] == 2


def test_select_features_by_group():
    f = build_features(_weather())
    assert all(c.startswith("cal_") for c in select_features(f.columns, ["calendar"]))
    assert "site_elevation_ft" in select_features(f.columns, ["site"])
