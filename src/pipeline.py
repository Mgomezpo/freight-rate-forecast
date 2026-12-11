"""Shared preparation + cross-validation used by experiments, tuning and the final training."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, features, models

EXP = data.ROOT / "experiments"


def prepare():
    """Returns (train, validation, december) as feature frames, plus the training row mask."""
    tr = data.clean_inputs(data.load("train_test.csv"))
    va = data.clean_inputs(data.load("validation.csv"))
    dec = data.load("december_chart_inputs.csv")
    cal = features.market_calendar([tr, va])
    quote_fill = float(va.loc[va.date.dt.month == 12, "quote_signal"].median())
    # December chart rows ship with city names only; coordinates are constant per city across files.
    coords = pd.concat([f[[f"{s}", f"{s}_lat", f"{s}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
                        for f in (tr, va) for s in ("pickup", "delivery")]).drop_duplicates("city").set_index("city")
    for s in ("pickup", "delivery"):
        dec[f"{s}_lat"] = dec[s].map(coords["lat"])
        dec[f"{s}_lon"] = dec[s].map(coords["lon"])
    tr = features.build(tr, cal)
    va = features.build(va, cal)
    dec = features.build(dec, cal, quote_fill=quote_fill)
    tr["bad_label"] = data.flag_bad_labels(tr)
    return tr, va, dec


def cv_model(name: str, tr: pd.DataFrame, params: dict | None = None, feats=None, drop_bad=True, return_oof=False):
    """Forward-in-time CV. Early stopping uses the last 30 days of each training window, never the test months.
    Scores are computed on ALL test rows (bad labels included) and on clean rows, so the cleaning
    cannot flatter the score."""
    feats = feats or features.FEATURES
    fit = models.FITTERS[name]
    rows, oof = [], pd.Series(np.nan, index=tr.index)
    for k, (trm, tem) in enumerate(models.fold_masks(tr["date"])):
        fit_rows = tr[trm & (~tr["bad_label"].values if drop_bad else True)]
        cutoff = fit_rows["date"].max() - pd.Timedelta(days=30)
        inner_tr, inner_es = fit_rows[fit_rows.date <= cutoff], fit_rows[fit_rows.date > cutoff]
        m = fit(inner_tr[feats].astype(float), models.target(inner_tr),
                inner_es[feats].astype(float), models.target(inner_es), params)
        n = models.best_iter(m)
        # refit on the full training window with the found number of rounds
        p2 = dict(params or {})
        key = {"lgb": "n_estimators", "xgb": "n_estimators", "cat": "iterations"}[name]
        p2[key] = max(n, 50)
        m = fit(fit_rows[feats].astype(float), models.target(fit_rows), None, None, p2)
        te = tr[tem]
        pred = models.to_rate(m.predict(te[feats].astype(float)), te["distance"])
        oof.loc[te.index] = pred
        clean = ~te["bad_label"].values
        r = {"fold": k, "rounds": n, **{f"all_{a}": b for a, b in models.metrics(te.posted_rate, pred).items()},
             **{f"clean_{a}": b for a, b in models.metrics(te.posted_rate[clean], pred[clean]).items()}}
        rows.append(r)
    res = pd.DataFrame(rows)
    return (res, oof) if return_oof else res


def log_experiment(tag: str, res: pd.DataFrame, note: str = ""):
    EXP.mkdir(exist_ok=True)
    summary = {"tag": tag, "time": time.strftime("%Y-%m-%d %H:%M"), "note": note,
               **{c: round(float(res[c].mean()), 4) for c in res.columns if c != "fold"}}
    with open(EXP / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    return summary
