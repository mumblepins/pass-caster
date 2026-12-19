import numpy as np
import pandas as pd

from passcast.train import evaluate_time_split


def test_time_split_purges_windows_crossing_cutoff():
    rng = np.random.default_rng(0)
    t = pd.date_range("2026-12-01", periods=24 * 10, freq="h", tz="UTC")
    snow = rng.random(len(t))
    y = (snow > 0.7).astype(float)
    d = pd.DataFrame({"time_utc": t, "pass_key": "white", "state_level_now": 0.0,
                      "wx_next_snow_6h": snow, "y_6h_ge2": y})
    seen = {}

    def spy():
        from passcast.train import make_logreg
        m = make_logreg(C=1.0)
        fit = m.fit
        def record(X, yy):
            seen["n"] = len(X)
            return fit(X, yy)
        m.fit = record
        return m

    r = evaluate_time_split(d, "2026-12-06", spy).iloc[0]
    assert seen["n"] == r["n_train"] == 24 * 5 - 6 + 1   # windows ending after the cutoff dropped
    assert r["n_test"] == 24 * 5 and r["auc"] > 0.9
