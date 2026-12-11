"""Model ladder, rung 0-1: naive baselines and first untuned boosters. Run: python -m src.baselines"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features, models
from .pipeline import cv_model, log_experiment, prepare


def baseline_rpm(tr):
    rows = []
    for k, (trm, tem) in enumerate(models.fold_masks(tr["date"])):
        fit, te = tr[trm & ~tr.bad_label.values], tr[tem]
        rpm = (fit.posted_rate / fit.distance)
        band = lambda d: pd.cut(d, [0, 250, 500, 1000, 1500, 2500, 9999])
        ref = rpm.groupby([fit.equipment, band(fit.distance)], observed=True).median()
        key = pd.MultiIndex.from_arrays([te.equipment, band(te.distance)])
        pred = ref.reindex(key).values * te.distance.values
        rows.append({"fold": k, **{f"all_{a}": b for a, b in models.metrics(te.posted_rate, pred).items()}})
    return pd.DataFrame(rows)


def main():
    tr, va, dec = prepare()
    print("bad labels flagged:", int(tr.bad_label.sum()), f"({tr.bad_label.mean():.2%})")
    print(log_experiment("baseline_rpm_equip_distband", baseline_rpm(tr), "median $/mi by equipment x distance band"))
    no_market = [f for f in features.FEATURES if f not in {"market_index", "mi_day", "mi_day_dev", "mi_7d", "market_index_missing"}]
    for name in ["lgb", "xgb", "cat"]:
        print(log_experiment(f"{name}_default", cv_model(name, tr), "default params, all features"))
    print(log_experiment("lgb_no_market", cv_model("lgb", tr, feats=no_market), "ablation: without market features"))
    print(log_experiment("lgb_keep_bad_labels", cv_model("lgb", tr, drop_bad=False), "ablation: train on corrupted labels too"))
    no_quote = [f for f in features.FEATURES if f != "quote_signal"]
    print(log_experiment("lgb_no_quote", cv_model("lgb", tr, feats=no_quote), "ablation: without quote_signal"))


if __name__ == "__main__":
    main()
