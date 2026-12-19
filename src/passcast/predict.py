"""Score the live Open-Meteo forecast with trained models.

Example:
    python -m passcast.predict snoqualmie
"""

from __future__ import annotations

import sys

import joblib
import pandas as pd

from passcast.features import build_features
from passcast.labels import LEVEL_NAMES
from passcast.train import MODEL_DIR
from passcast.weather import live_forecast


def predict(pass_key: str) -> pd.DataFrame:
    feats = build_features(live_forecast(pass_key))
    now = pd.Timestamp.now(tz="UTC").floor("h")
    row = feats[feats["time_utc"] == now]
    if row.empty:
        row = feats.iloc[[len(feats) // 2]]
    row = pd.get_dummies(row, columns=["pass_key"], prefix="pass")

    out = []
    for path in sorted(MODEL_DIR.glob("y_*.joblib")):
        bundle = joblib.load(path)
        X = row.reindex(columns=bundle["features"], fill_value=0)
        prob = bundle["model"].predict_proba(X)[0, 1]
        _, h, th = path.stem.split("_")              # y_24h_ge2
        out.append({"horizon": h, "at_least": LEVEL_NAMES[int(th[2:])], "probability": round(prob, 3)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "snoqualmie"
    print(predict(key).to_string(index=False))
