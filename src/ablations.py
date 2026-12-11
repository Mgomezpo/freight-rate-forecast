"""Rung 2: which market/time features generalise forward in time. Run: python -m src.ablations"""
import warnings; warnings.filterwarnings("ignore")
from . import features
from .pipeline import cv_model, log_experiment, prepare

MARKET = {"market_index", "mi_day", "mi_day_dev", "mi_7d", "market_index_missing"}
BASE = [f for f in features.FEATURES if f not in MARKET]

def main():
    tr, va, dec = prepare()
    runs = {
        "lgb_l2_no_market": ("lgb", BASE, {"objective": "regression"}),
        "lgb_mi_row_only": ("lgb", BASE + ["market_index"], None),
        "lgb_mi_dev_only": ("lgb", BASE + ["mi_day_dev"], None),
        "lgb_no_market_no_calendar": ("lgb", [f for f in BASE if f not in {"dow", "is_weekend", "days_to_holiday"}], None),
        "xgb_l2_no_market": ("xgb", BASE, None),
        "cat_rmse_no_market": ("cat", BASE, None),
    }
    for tag, (m, feats, params) in runs.items():
        print(log_experiment(tag, cv_model(m, tr, params=params, feats=feats), tag))

if __name__ == "__main__":
    main()
