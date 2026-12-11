"""Rung 3: hyperparameter search. Run: python -m src.tune --model lgb --minutes 30

Optuna (TPE sampler + median pruner) over three forward-in-time folds whose test months end in September.
October is a holdout that tuning never sees; it is scored once at the end of the search (src.holdout).
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import optuna

from . import features, models
from .pipeline import EXP, prepare

warnings.filterwarnings("ignore")

TUNE_FOLDS = [
    ("2025-01-01", "2025-05-31", "2025-06-01", "2025-07-31"),
    ("2025-01-01", "2025-06-30", "2025-07-01", "2025-08-31"),
    ("2025-01-01", "2025-07-31", "2025-08-01", "2025-09-30"),
]


HALF_LIVES = [0, 120, 90, 60, 45, 30]  # days; 0 = all months weigh the same


def space(trial, name):
    return _space(trial, name) | {"half_life": trial.suggest_categorical("half_life", HALF_LIVES)}


def _space(trial, name):
    if name == "lgb":
        return dict(
            objective=trial.suggest_categorical("objective", ["regression", "huber"]),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 200, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            min_split_gain=trial.suggest_float("min_split_gain", 0.0, 0.01),
        )
    if name == "xgb":
        return dict(
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 11),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 100, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            gamma=trial.suggest_float("gamma", 0.0, 0.01),
        )
    if name == "cat":
        return dict(
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            depth=trial.suggest_int("depth", 4, 10),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.1, 30, log=True),
            random_strength=trial.suggest_float("random_strength", 0.0, 3.0),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 2.0),
            border_count=trial.suggest_categorical("border_count", [128, 254]),
        )
    raise ValueError(name)


def score_fold(name, tr, params, fold, feats):
    """Fit on the training window (early stopping on its last 30 days), return clean MAE in dollars."""
    a, b, c, d = fold
    fit = tr[tr.date.between(a, b) & ~tr.bad_label]
    te = tr[tr.date.between(c, d) & ~tr.bad_label]
    cut = fit.date.max() - np.timedelta64(30, "D")
    i_tr, i_es = fit[fit.date <= cut], fit[fit.date > cut]
    params, half_life = models.split_params(params)
    m = models.FITTERS[name](i_tr[feats].astype(float), models.target(i_tr),
                             i_es[feats].astype(float), models.target(i_es), params,
                             weight=models.recency_weights(i_tr.date, cut, half_life))
    pred = models.to_rate(m.predict(te[feats].astype(float)), te.distance)
    return float(np.mean(np.abs(pred - te.posted_rate))), models.best_iter(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["lgb", "xgb", "cat"])
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()

    tr, _, _ = prepare()
    feats = features.MODEL_FEATURES
    thread_key = {"lgb": "n_jobs", "xgb": "n_jobs", "cat": "thread_count"}[args.model]

    def objective(trial):
        params = space(trial, args.model) | {thread_key: args.jobs}
        maes, iters = [], []
        for k, fold in enumerate(TUNE_FOLDS):
            mae, it = score_fold(args.model, tr, params, fold, feats)
            maes.append(mae); iters.append(it)
            trial.report(float(np.mean(maes)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("rounds", int(np.mean(iters)))
        return float(np.mean(maes))

    study = optuna.create_study(
        direction="minimize", study_name=f"{args.model}",
        sampler=optuna.samplers.TPESampler(seed=models.SEED, n_startup_trials=12, multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0),
        storage=f"sqlite:///{(EXP / f'optuna_{args.model}.db').as_posix()}", load_if_exists=True,
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, timeout=args.minutes * 60, gc_after_trial=True)

    best = study.best_trial
    out = {"model": args.model, "cv_clean_MAE": round(best.value, 3), "rounds": best.user_attrs.get("rounds"),
           "params": best.params, "n_trials": len(study.trials),
           "n_complete": sum(t.state.name == "COMPLETE" for t in study.trials)}
    (EXP / f"best_params_{args.model}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
