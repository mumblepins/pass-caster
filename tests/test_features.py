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


def test_forecast_run_features_use_only_available_runs():
    from passcast.features import forecast_run_features
    from passcast.nbm import nbm_runs

    from test_nbm import _nbm_rows
    rows = pd.concat([_nbm_rows("2023-12-15 00:00", snow_at_step=12),
                      _nbm_rows("2023-12-15 12:00", snow_at_step=48)])
    f = forecast_run_features(nbm_runs(rows), "nbm_").set_index("time_utc")
    t = lambda h: pd.Timestamp("2023-12-15", tz="UTC") + pd.Timedelta(hours=h)  # noqa: E731
    assert f.index.min() == t(3)                         # 00z usable from 03z
    assert f.loc[t(3), "nbm_age_h"] == 3
    assert f.loc[t(3), "nbm_snow_sum_6h"] == 3.0         # hours 4..9: 7, 8, 9 snow
    assert f.loc[t(3), "nbm_snow_sum_12h"] == 6.0
    assert f.loc[t(14), "nbm_age_h"] == 14               # 12z not usable until 15z
    assert f.loc[t(15), "nbm_age_h"] == 3
    assert f.loc[t(15), "nbm_snow_sum_48h"] == 6.0       # +4..+48 of the 12z run (truncated at 48)
    assert f.loc[t(15), "nbm_snow_sum_24h"] == 0.0
    assert f.loc[t(15) + pd.Timedelta(hours=30), "nbm_snow_sum_24h"] == 6.0
    assert "nbm_snow_level_min_24h" not in f            # all-NaN field is skipped


def test_obs_features_windows_gaps_and_lapse():
    from passcast.features import obs_features
    t = pd.date_range("2024-01-01", periods=72, freq="h", tz="UTC")
    obs = pd.DataFrame({"time_utc": t, "pass_key": "white", "temp_f": 30.0, "rh_pct": 90.0,
                        "precip_in": 0.1, "snow_depth_in": np.r_[np.full(48, 50.0), np.full(24, 60.0)],
                        "new_snow_24h_in": 0.0})
    obs.loc[10:30, "precip_in"] = np.nan                         # station gap
    f = obs_features(obs, station_elevation_ft={"white": 5800}).set_index("time_utc")
    assert abs(f["obs_temp_f"].iloc[0] - (30 + 1300 * 3.57 / 1000)) < 1e-9   # moved down to 4500 ft
    assert np.isnan(f["obs_precip_24h"].iloc[30])                # 21 of 24 hours missing
    assert abs(f["obs_precip_6h"].iloc[-1] - 0.6) < 1e-9
    assert f["obs_cold_precip_24h"].iloc[-1] == 0                # 34.6 F at the pass: not cold
    assert f["obs_depth_change_24h"].iloc[-1] == 10 and f["obs_new_snow_72h"].iloc[-1] == 10
