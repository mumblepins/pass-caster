from passcast.nbm import parse_idx, wanted_messages

IDX = """1:0:d=2023121512:TMP:2 m above ground:12 hour fcst:
2:100:d=2023121512:TMP:2 m above ground:12 hour fcst:ens std dev
3:250:d=2023121512:APCP:surface:6-12 hour acc fcst:prob >0.254:prob fcst 255/255
4:300:d=2023121512:APCP:surface:6-12 hour acc fcst:
5:420:d=2023121512:APCP:surface:11-12 hour acc fcst:
6:500:d=2023121512:ASNOW:surface:6-12 hour acc fcst:
"""


def test_parse_idx_byte_ranges():
    idx = parse_idx(IDX)
    assert (idx[0]["start"], idx[0]["end"]) == (0, 99)
    assert idx[-1]["end"] is None
    assert idx[1]["extra"] == "ens std dev" and idx[0]["extra"] == ""


def test_wanted_messages_picks_6h_totals_not_probabilities():
    m = wanted_messages(parse_idx(IDX), 12)
    assert m["qpf_6h_in"]["start"] == 300          # not the probability or 1-hour total
    assert m["temp_sd_f"]["start"] == 100
    assert m["snow_6h_in"]["start"] == 500
    assert "snow_level_ft" not in m               # absent in this inventory


def _nbm_rows(cycle, snow_at_step=12, temps=None):
    import pandas as pd
    cycle = pd.Timestamp(cycle, tz="UTC")
    steps = list(range(6, 49, 6))
    temps = temps or [30.0 + i for i in range(len(steps))]
    return pd.DataFrame({
        "cycle_utc": cycle, "valid_utc": [cycle + pd.Timedelta(hours=s) for s in steps],
        "step_h": steps, "pass_key": "snoqualmie",
        "qpf_6h_in": [0.6 if s == snow_at_step else 0.0 for s in steps],
        "snow_6h_in": [6.0 if s == snow_at_step else 0.0 for s in steps],
        "temp_f": temps, "temp_sd_f": 2.0, "gust_mph": 20.0, "snow_level_ft": float("nan"),
    })


def test_nbm_runs_spreads_totals_and_interpolates():
    from passcast.nbm import nbm_runs
    r = nbm_runs(_nbm_rows("2023-12-15 00:00")).set_index("valid_utc")
    t0 = r.index[0] - __import__("pandas").Timedelta(hours=1)
    h = lambda n: t0 + __import__("pandas").Timedelta(hours=n)  # noqa: E731
    assert len(r) == 48
    assert r.loc[h(6), "snow_in"] == 0 and r.loc[h(7), "snow_in"] == 1.0 and r.loc[h(12), "snow_in"] == 1.0
    assert r["snow_in"].sum() == 6.0
    assert r.loc[h(1), "temp_f"] == 30.0 and r.loc[h(9), "temp_f"] == 30.5 and r.loc[h(12), "temp_f"] == 31.0
    assert r["snow_level_ft"].isna().all()
