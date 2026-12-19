"""Train one probabilistic classifier per (horizon, threshold) target.

Evaluation holds out the most recent winter season(s); never use random splits.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from passcast.features import FEATURE_GROUPS, season_of, select_features

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


def make_model():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                              min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                              verbose=-1)
    except ImportError:  # fallback keeps the pipeline runnable without lightgbm
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03)


def feature_columns(df: pd.DataFrame, groups=FEATURE_GROUPS) -> list[str]:
    """Feature groups (see features.FEATURE_GROUPS) plus pass one-hots."""
    return select_features(df.columns, groups) + [c for c in df.columns if c.startswith("pass_")]


def train_all(data: pd.DataFrame, test_seasons: int = 1, groups=FEATURE_GROUPS) -> pd.DataFrame:
    """data = features merged with targets (see labels.add_targets), one row per pass-hour."""
    data = data.copy()
    data["season"] = season_of(data["time_utc"])
    data = pd.get_dummies(data, columns=["pass_key"], prefix="pass")
    seasons = sorted(data["season"].unique())
    test = set(seasons[-test_seasons:])
    X_cols = feature_columns(data, groups)
    MODEL_DIR.mkdir(exist_ok=True)

    results = []
    for target in [c for c in data.columns if c.startswith("y_")]:
        d = data.dropna(subset=[target])
        tr, te = d[~d["season"].isin(test)], d[d["season"].isin(test)]
        if tr[target].nunique() < 2 or te.empty:
            continue
        model = make_model().fit(tr[X_cols], tr[target])
        p = model.predict_proba(te[X_cols])[:, 1]
        base = np.full_like(p, tr[target].mean())
        results.append({
            "target": target,
            "test_positive_rate": te[target].mean(),
            "auc": roc_auc_score(te[target], p) if te[target].nunique() > 1 else np.nan,
            "brier": brier_score_loss(te[target], p),
            "brier_climatology": brier_score_loss(te[target], base),
        })
        joblib.dump({"model": model, "features": X_cols}, MODEL_DIR / f"{target}.joblib")
    return pd.DataFrame(results)


if __name__ == "__main__":
    raise SystemExit(
        "Assemble a training table first (see notebooks/), then call train_all(df)."
    )
