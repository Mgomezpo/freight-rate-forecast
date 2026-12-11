"""Validation scheme and the three gradient-boosting models.

Validation mirrors the real task: validation.csv is the two months *after* the labeled data (Nov-Dec after
Jan-Oct). So every fold trains on the past and predicts the next two months, never the other way around.
The model learns log(rate per mile); predictions are converted back to dollars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42

# Expanding-window, forward-in-time folds: train up to month m, predict months m+1..m+2.
FOLDS = [
    ("2025-01-01", "2025-06-30", "2025-07-01", "2025-08-31"),
    ("2025-01-01", "2025-07-31", "2025-08-01", "2025-09-30"),
    ("2025-01-01", "2025-08-31", "2025-09-01", "2025-10-31"),
]


def fold_masks(dates: pd.Series):
    for tr_start, tr_end, te_start, te_end in FOLDS:
        tr = dates.between(tr_start, tr_end)
        te = dates.between(te_start, te_end)
        yield tr.values, te.values


def target(df: pd.DataFrame) -> np.ndarray:
    return np.log(df["posted_rate"].values / df["distance"].values)


def to_rate(pred_log_rpm: np.ndarray, distance) -> np.ndarray:
    return np.exp(pred_log_rpm) * np.asarray(distance)


def metrics(y_rate, p_rate) -> dict:
    y, p = np.asarray(y_rate), np.asarray(p_rate)
    err = p - y
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE": float(np.mean(np.abs(err) / y) * 100),
        "R2": float(1 - np.sum(err**2) / np.sum((y - y.mean()) ** 2)),
    }


def recency_weights(dates: pd.Series, end, half_life_days: float | None) -> np.ndarray | None:
    """Sample weights that halve every `half_life_days` before `end`. None or 0 means equal weights.

    Without a live price-level signal the model can only learn the level from the past; weighting recent
    months more lets it follow the latest level instead of the ten-month average."""
    if not half_life_days:
        return None
    age = (pd.Timestamp(end) - pd.to_datetime(dates)).dt.days.clip(lower=0).values
    return 0.5 ** (age / float(half_life_days))


def split_params(params: dict | None) -> tuple[dict, float | None]:
    """Separates the training-data setting half_life (days) from the booster's own parameters."""
    p = dict(params or {})
    return p, p.pop("half_life", None)


# ---------- model factories ----------

def fit_lgb(Xtr, ytr, Xva=None, yva=None, params=None, weight=None):
    import lightgbm as lgb
    p = dict(objective="huber", alpha=0.15, learning_rate=0.03, num_leaves=63, min_child_samples=40,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_estimators=3000,
             random_state=SEED, verbose=-1, n_jobs=8)
    p.update(params or {})
    m = lgb.LGBMRegressor(**p)
    if Xva is not None:
        m.fit(Xtr, ytr, sample_weight=weight, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(150, verbose=False)])
    else:
        m.fit(Xtr, ytr, sample_weight=weight)
    return m


def fit_xgb(Xtr, ytr, Xva=None, yva=None, params=None, weight=None):
    import xgboost as xgb
    p = dict(objective="reg:squarederror", learning_rate=0.03, max_depth=7,
             min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, n_estimators=3000,
             tree_method="hist", random_state=SEED, n_jobs=8)
    p.update(params or {})
    if Xva is not None:
        p["early_stopping_rounds"] = 150
    m = xgb.XGBRegressor(**p)
    m.fit(Xtr, ytr, sample_weight=weight, eval_set=[(Xva, yva)] if Xva is not None else None, verbose=False)
    return m


def fit_cat(Xtr, ytr, Xva=None, yva=None, params=None, weight=None):
    from catboost import CatBoostRegressor
    p = dict(loss_function="RMSE", learning_rate=0.05, depth=8, l2_leaf_reg=3.0, iterations=3000,
             random_seed=SEED, verbose=False, thread_count=8)
    p.update(params or {})
    m = CatBoostRegressor(**p)
    if Xva is not None:
        m.fit(Xtr, ytr, sample_weight=weight, eval_set=(Xva, yva), early_stopping_rounds=150)
    else:
        m.fit(Xtr, ytr, sample_weight=weight)
    return m


FITTERS = {"lgb": fit_lgb, "xgb": fit_xgb, "cat": fit_cat}


def best_iter(model) -> int:
    for attr in ("best_iteration_", "best_iteration"):
        v = getattr(model, attr, None)
        if v is not None and v > 0:
            return int(v) + 1
    if hasattr(model, "get_best_iteration"):
        return int(model.get_best_iteration()) + 1
    return 0
