import numpy as np
import pandas as pd

from passcast.dataset import labels_hourly


def _ev(rows):
    return pd.DataFrame([{"pass_key": "white", "observed_utc": pd.Timestamp(t, tz="UTC"), "level": float(lv)}
                         for t, lv in rows])


def test_labels_state_targets_and_end_mask():
    ev = _ev([("2026-12-01 00:00", 0), ("2026-12-01 10:30", 3), ("2026-12-01 14:10", 0)])
    checked = pd.Timestamp("2026-12-03 00:00", tz="UTC")
    d = labels_hourly(ev, checked).set_index("time_utc")
    h = lambda x: pd.Timestamp("2026-12-01", tz="UTC") + pd.Timedelta(hours=x)  # noqa: E731

    # state is what was known at the start of the hour: the 10:30 change shows from 11:00
    assert d.loc[h(10), "state_level_now"] == 0 and d.loc[h(11), "state_level_now"] == 3
    assert d.loc[h(14), "state_level_now"] == 3 and d.loc[h(15), "state_level_now"] == 0
    assert d.loc[h(12), "state_hours_since_change"] == 1.5
    # targets cover t .. t+h: the 10:30 change is within 6 h of 05:00 but not of 04:00
    assert d.loc[h(4), "y_6h_ge2"] == 0 and d.loc[h(5), "y_6h_ge2"] == 1
    assert d.loc[h(14), "y_6h_ge2"] == 1                       # still level 3 at 14:00
    assert d.loc[h(15), "y_6h_ge2"] == 0
    # windows that pass the last check are unknown, not negative
    assert d.loc[h(42), "y_6h_ge2"] == 0                       # window ends at the last check
    assert np.isnan(d.loc[h(43), "y_6h_ge2"])
    assert d.index.max() == h(47)
