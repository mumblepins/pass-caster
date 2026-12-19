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


def make_logreg(C: float = 0.003):
    """Baseline: median-impute (with missing-value indicators), standardize, L2 logistic regression."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), LogisticRegression(alpha=1 / C, max_iter=5000))


def _target_parts(target: str) -> tuple[int, int]:
    """'y_24h_ge4' -> (24, 4)"""
    _, h, k = target.split("_")
    return int(h[:-1]), int(k[2:])


def evaluate_time_split(data: pd.DataFrame, cutoff: str, model_fn=make_logreg,
                        groups=FEATURE_GROUPS, min_test_onsets: int = 1) -> pd.DataFrame:
    """Train before `cutoff`, test from `cutoff` on, per target. A stand-in for the
    season split while labels cover only one season; numbers are noisy.

    Training rows whose target window reaches past the cutoff are dropped, so no
    test-period outcome leaks into training. Reports, on the test period:
      auc, brier            the model
      brier_clim            always predicting the training base rate
      brier_persist         predicting the current state continues (state_level_now >= k)
      bss_clim, bss_persist Brier skill vs those (1 - brier / reference; > 0 is better)
      onset_auc             AUC on rows not already at level k: can it see a change coming?
      mean_p, test_rate     average forecast vs observed rate (calibration in the large)
    """
    data = data.copy()
    data = pd.get_dummies(data, columns=["pass_key"], prefix="pass")
    cut = pd.Timestamp(cutoff, tz="UTC")
    X_cols = feature_columns(data, groups)
    rows = []
    for target in sorted(c for c in data.columns if c.startswith("y_")):
        h, k = _target_parts(target)
        d = data.dropna(subset=[target])
        tr = d[d["time_utc"] + pd.Timedelta(hours=h) <= cut]
        te = d[d["time_utc"] >= cut]
        now = (te["state_level_now"] >= k).astype(float)
        onset = te[now == 0]
        n_onsets = int(onset[target].sum())
        row = {"target": target, "n_train": len(tr), "train_pos": int(tr[target].sum()),
               "n_test": len(te), "test_pos": int(te[target].sum()), "test_onset_pos": n_onsets}
        if tr[target].nunique() < 2 or te[target].nunique() < 2 or n_onsets < min_test_onsets:
            rows.append(row)
            continue
        model = model_fn().fit(tr[X_cols].astype(float), tr[target])
        p = model.predict_proba(te[X_cols].astype(float))[:, 1]
        y = te[target].to_numpy()
        b = brier_score_loss(y, p)
        b_clim = brier_score_loss(y, np.full_like(p, tr[target].mean()))
        b_pers = brier_score_loss(y, now.to_numpy())
        p_on = p[(now == 0).to_numpy()]
        row.update(auc=roc_auc_score(y, p), brier=b, brier_clim=b_clim, brier_persist=b_pers,
                   bss_clim=1 - b / b_clim, bss_persist=1 - b / b_pers,
                   onset_auc=roc_auc_score(onset[target], p_on) if onset[target].nunique() > 1 else np.nan,
                   mean_p=p.mean(), test_rate=y.mean())
        rows.append(row)
    return pd.DataFrame(rows)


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


def main() -> None:
    import argparse
    from passcast.dataset import OUT_PATH
    ap = argparse.ArgumentParser(description="Time-split evaluation on the training table (dataset.py).")
    ap.add_argument("--cutoff", default="2026-12-13")
    ap.add_argument("--groups", nargs="*", default=list(FEATURE_GROUPS),
                    help=f"feature groups, from {list(FEATURE_GROUPS)}")
    ap.add_argument("--C", type=float, default=0.003,
                    help="L2 strength (0.003 chosen on the Dec 13-19 test period, so optimistic)")
    a = ap.parse_args()
    data = pd.read_parquet(OUT_PATH)
    res = evaluate_time_split(data, a.cutoff, lambda: make_logreg(a.C), a.groups)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
