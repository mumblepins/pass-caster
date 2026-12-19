import json
from datetime import datetime, timezone

from passcast.wsdot_weather import nearest_pass, reading_utc, to_rows


def test_reading_time_is_pacific():
    assert reading_utc("2026-12-18T21:45:00") == "2026-12-19T05:45:00+00:00"
    assert reading_utc(None) is None


def test_nearest_pass():
    assert nearest_pass(47.41, -121.41)[0] == "snoqualmie"
    assert nearest_pass(47.61, -122.33)[0] is None       # Seattle
    assert nearest_pass(None, None)[0] is None


def test_to_rows_keeps_only_stations_near_passes():
    payload = [
        {"StationId": 1, "StationName": "I-90 Snoqualmie Summit", "Latitude": 47.42, "Longitude": -121.41,
         "ReadingTime": "/Date(1766120400000-0800)/", "AirTemperature": 31.5, "SnowDepth": 17,
         "SurfaceMeasurements": [{"SurfaceTemperature": 30.2}], "SubSurfaceMeasurements": None},
        {"StationId": 2, "StationName": "Seattle", "Latitude": 47.61, "Longitude": -122.33},
    ]
    df = to_rows(payload, datetime(2026, 12, 19, tzinfo=timezone.utc))
    assert df["StationId"].tolist() == [1]
    assert df["pass_key"].iloc[0] == "snoqualmie" and df["reading_utc"].iloc[0].startswith("2025-12-19")
    assert json.loads(df["surface_json"].iloc[0]) == [{"SurfaceTemperature": 30.2}]
