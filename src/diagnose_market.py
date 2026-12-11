"""Finding 4, reproducible: market_index helps in-sample but biases forward predictions.
Run: python -m src.diagnose_market  -> experiments/market_trap.json"""
import json
import warnings

import numpy as np

from . import features
from .pipeline import EXP, cv_model, prepare

warnings.filterwarnings("ignore")


def main():
    tr, _, _ = prepare()
    clean = ~tr.bad_label
    out = {}
    with_market = features.MODEL_FEATURES + sorted(features.MARKET)
    for tag, feats in [("without_market", features.MODEL_FEATURES), ("with_market", with_market)]:
        res, oof = cv_model("lgb", tr, feats=feats, return_oof=True)
        m = oof.notna() & clean
        d = tr[m].assign(p=oof[m])
        d["log_err"] = np.log(d.p / d.posted_rate)
        out[tag] = {
            "clean_MAE": round(float(res.clean_MAE.mean()), 2),
            "bias_pct_by_month": {int(k): round(v * 100, 2) for k, v in d.groupby(d.date.dt.month).log_err.mean().items()},
        }
    c = tr[clean]
    rpm = c.posted_rate / c.distance
    month = c.date.dt.month
    out["monthly"] = {
        "rpm": {int(k): round(v, 4) for k, v in rpm.groupby(month).mean().items()},
        "market_index": {int(k): round(v, 4) for k, v in c.market_index.groupby(month).mean().items()},
    }
    (EXP / "market_trap.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
