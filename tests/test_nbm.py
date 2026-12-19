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
