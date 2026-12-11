"""Finding 8, reproducible: quote_signal switches meaning by month and is dead in November-December.
Run: python -m src.diagnose_quote  -> experiments/quote_regime.json

1. Per day, slope of quote_signal on log(distance) across that day's loads. Inputs only, so it runs on
   validation days too. It sits at -0.29, +0.29 or 0: three regimes.
2. Per month, the partial correlation between quote_signal and the price residual (after equipment and
   distance). About +0.86 or -0.84 in live months, 0 in August: the sign flips with the regime.
3. Forward one-month-ahead MAE of the same LightGBM with and without quote_signal. With it, the model
   breaks the first time a regime appears (April, August); without it, the error tracks price-level shifts.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from . import features, models
from .pipeline import EXP, log_experiment, prepare

warnings.filterwarnings("ignore")


def partial_corr_by_month(c: pd.DataFrame) -> dict:
    out = {}
    for m, g in c.groupby(c.date.dt.month):
        X = np.c_[np.ones(len(g)), np.log(g.distance), g.equipment.eq("Flatbed"), g.equipment.eq("Reefer")].astype(float)
        y = np.log(g.posted_rate / g.distance).values
        q = g.quote_signal.values
        rq = q - X @ np.linalg.lstsq(X, q, rcond=None)[0]
        ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        out[int(m)] = round(float(np.corrcoef(rq, ry)[0, 1]), 3)
    return out


def forward_by_month(c: pd.DataFrame, params: dict) -> list[dict]:
    with_q = features.MODEL_FEATURES + ["quote_signal"]
    rows = []
    for m in range(4, 11):
        end = pd.Timestamp(2025, m, 1) - pd.Timedelta(days=1)
        fit, te = c[c.date <= end], c[c.date.dt.month == m]
        r = {"month": m}
        for tag, feats in [("with_quote", with_q), ("without_quote", features.MODEL_FEATURES)]:
            mdl = models.fit_lgb(fit[feats].astype(float), models.target(fit), params=params)
            p = models.to_rate(mdl.predict(te[feats].astype(float)), te.distance)
            r[f"{tag}_MAE"] = round(float(np.mean(np.abs(p - te.posted_rate))), 2)
            r[f"{tag}_bias_pct"] = round(float(np.mean(np.log(p / te.posted_rate)) * 100), 2)
        rows.append(r)
        print(r)
    return rows


def main():
    tr, va, _ = prepare()
    clean = tr[~tr.bad_label]
    days = pd.concat([features.quote_regime_by_day(tr).assign(split="train"),
                      features.quote_regime_by_day(va).assign(split="validation")])
    days["month"] = pd.to_datetime(days.date).dt.month
    month_regime = days.groupby("month").agg(slope=("slope", "median"), resid_sd=("resid_sd", "median"),
                                             regime=("regime", lambda s: s.value_counts().idxmax()))
    # fixed, untuned LightGBM so the comparison does not favour either feature set
    params = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 63, "n_estimators": 800}
    fwd = forward_by_month(clean, params)
    out = {
        "daily": [{"d": str(r.date)[:10], "slope": round(r.slope, 3), "sd": round(r.resid_sd, 3), "regime": r.regime,
                   "split": r.split} for r in days.itertuples()],
        "monthly": {int(m): {"slope": round(float(r.slope), 3), "resid_sd": round(float(r.resid_sd), 3), "regime": r.regime}
                    for m, r in month_regime.iterrows()},
        "partial_corr": partial_corr_by_month(clean),
        "forward": fwd,
        "validation_dead_share": round(float((days[days.split == "validation"].regime == "dead").mean()), 3),
        "params": params,
    }
    (EXP / "quote_regime.json").write_text(json.dumps(out, indent=1))
    for tag in ["with_quote", "without_quote"]:
        res = pd.DataFrame([{"clean_MAE": r[f"{tag}_MAE"], "bias_pct": r[f"{tag}_bias_pct"]} for r in fwd])
        log_experiment(f"lgb_monthly_forward_{tag}", res, "one-month-ahead Apr-Oct, fixed params (quote regime check)")
    print(json.dumps({k: out[k] for k in ["monthly", "partial_corr", "validation_dead_share"]}, indent=1))


if __name__ == "__main__":
    main()
