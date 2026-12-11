"""Final training and predictions. Run: python -m src.train

1. Loads the tuned params of LightGBM, XGBoost and CatBoost (experiments/best_params_*.json).
2. Learns blend weights on out-of-fold predictions from the tuning folds (test months Jun-Sep).
3. Scores every model + the blend ONCE on the October holdout (trained Jan-Sep), which tuning never saw.
4. Retrains on all clean Jan-Oct loads and predicts validation.csv and the December chart rows.
5. Adds a P10-P90 band from LightGBM quantile models, with its coverage checked on the holdout.
Also: day-block bootstrap intervals, R² on log $/mile, and a two-months-ahead check (the December gap).
"""
from __future__ import annotations

import itertools
import json
import warnings

import numpy as np
import pandas as pd

from . import data, features, models
from .pipeline import EXP, prepare
from .tune import TUNE_FOLDS

warnings.filterwarnings("ignore")
OUT = data.ROOT / "outputs"
MODELS_DIR = data.ROOT / "models"
NAMES = ["lgb", "xgb", "cat"]
ROUNDS_KEY = {"lgb": "n_estimators", "xgb": "n_estimators", "cat": "iterations"}
FEATS = features.MODEL_FEATURES


def load_params():
    out = {}
    for n in NAMES:
        p = EXP / f"best_params_{n}.json"
        out[n] = json.loads(p.read_text()) if p.exists() else {"params": {}, "rounds": 1500}
    return out


def fit_fixed(name, df, params, rounds):
    p, half_life = models.split_params(params)
    p[ROUNDS_KEY[name]] = int(rounds)
    w = models.recency_weights(df.date, df.date.max(), half_life)
    return models.FITTERS[name](df[FEATS].astype(float), models.target(df), None, None, p, weight=w)


def fit_es(name, df, params):
    cut = df.date.max() - np.timedelta64(30, "D")
    a, b = df[df.date <= cut], df[df.date > cut]
    p, half_life = models.split_params(params)
    return models.FITTERS[name](a[FEATS].astype(float), models.target(a), b[FEATS].astype(float), models.target(b), p,
                                weight=models.recency_weights(a.date, cut, half_life))


def blend_weights(oof: pd.DataFrame, y: np.ndarray, step=0.05):
    """Grid over the simplex, minimising MAE in dollars. Small, transparent, hard to overfit."""
    best = (np.inf, None)
    grid = np.arange(0, 1 + 1e-9, step)
    for w1, w2 in itertools.product(grid, grid):
        if w1 + w2 > 1 + 1e-9:
            continue
        w = np.array([w1, w2, 1 - w1 - w2])
        mae = np.mean(np.abs(oof.values @ w - y))
        if mae < best[0]:
            best = (mae, w)
    return dict(zip(oof.columns, best[1].round(3))), best[0]


def r2_log_rpm(y_rate, p_rate, distance):
    """R² on log(rate per mile): how much of the price *per mile* the model explains, with distance taken out.
    Plain R² on dollars is ~0.99 even for the baseline, because distance alone spreads rates from $200 to $6,700."""
    y, p = np.log(np.asarray(y_rate) / distance), np.log(np.asarray(p_rate) / distance)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def day_bootstrap(te, pred, base, reps=2000, seed=0):
    """95% intervals for MAE and for the gain over the baseline, resampling whole days (loads on the same day
    share market conditions, so they are not independent)."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"day": te.date.values, "em": np.abs(pred - te.posted_rate.values), "eb": np.abs(base - te.posted_rate.values)})
    g = d.groupby("day").agg(em=("em", "sum"), eb=("eb", "sum"), n=("em", "size"))
    idx = rng.integers(0, len(g), size=(reps, len(g)))
    em, eb, n = g.em.values[idx].sum(1), g.eb.values[idx].sum(1), g.n.values[idx].sum(1)
    mae, gain = em / n, 1 - em / eb
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
    return {"MAE_ci95": ci(mae), "gain_vs_baseline_ci95": ci(gain * 100), "days": len(g), "reps": reps}


def segment_errors(te, pred):
    d = te.assign(pred=pred, abs_err=np.abs(pred - te.posted_rate), ape=np.abs(pred - te.posted_rate) / te.posted_rate)
    d["distance_band"] = pd.cut(d.distance, [0, 250, 500, 1000, 1500, 2500, 9999]).astype(str)
    rows = []
    for col in ["equipment", "distance_band", "dow"]:
        g = d.groupby(col).agg(n=("abs_err", "size"), MAE=("abs_err", "mean"), MAPE=("ape", "mean"))
        g["MAPE"] *= 100
        rows.append(g.round(2).reset_index().rename(columns={col: "segment"}).assign(by=col))
    return pd.concat(rows)


def main():
    OUT.mkdir(exist_ok=True); MODELS_DIR.mkdir(exist_ok=True)
    tr, va, dec = prepare()
    clean = tr[~tr.bad_label]
    cfg = load_params()
    for n in NAMES:
        cfg[n]["params"] = {k: v for k, v in cfg[n]["params"].items()}
    report = {"bad_labels_dropped": int(tr.bad_label.sum()), "train_rows": len(tr), "clean_rows": len(clean)}

    # ---- 2. out-of-fold predictions on the tuning folds -> blend weights
    oof_parts = []
    for a, b, c, d in TUNE_FOLDS:
        fit = clean[clean.date.between(a, b)]
        te = clean[clean.date.between(c, d)]
        cols = {}
        for n in NAMES:
            m = fit_es(n, fit, cfg[n]["params"])
            cols[n] = models.to_rate(m.predict(te[FEATS].astype(float)), te.distance)
        oof_parts.append(pd.DataFrame(cols, index=te.index).assign(y=te.posted_rate.values))
    oof = pd.concat(oof_parts)
    weights, oof_mae = blend_weights(oof[NAMES], oof.y.values)
    report["blend_weights"] = weights
    report["oof_MAE"] = {n: round(float(np.mean(np.abs(oof[n] - oof.y))), 2) for n in NAMES} | {"blend": round(oof_mae, 2)}
    # per-fold clean MAE per model (for the report's training deep dive)
    report["oof_fold_MAE"] = {
        "folds": [{"train": f"{a} to {b}", "test": f"{c} to {d}"} for a, b, c, d in TUNE_FOLDS],
        **{n: [round(float(np.mean(np.abs(p[n] - p.y))), 2) for p in oof_parts] for n in NAMES},
        "blend": [round(float(np.mean(np.abs(p[NAMES].values @ np.array([weights[n] for n in NAMES]) - p.y))), 2)
                  for p in oof_parts],
    }
    print("blend weights", weights, "oof MAE", report["oof_MAE"])

    # ---- 3. October holdout: train Jan-Sep, score once
    fit = clean[clean.date <= "2025-09-30"]
    te_all = tr[tr.date >= "2025-10-01"]
    te = te_all[~te_all.bad_label]
    preds = {}
    for n in NAMES:
        m = fit_fixed(n, fit, cfg[n]["params"], cfg[n]["rounds"] * 1.05)
        preds[n] = models.to_rate(m.predict(te_all[FEATS].astype(float)), te_all.distance)
    preds["blend"] = sum(weights[n] * preds[n] for n in NAMES)
    # baseline for reference: median $/mi by equipment x distance band
    band = lambda s: pd.cut(s, [0, 250, 500, 1000, 1500, 2500, 9999])
    ref = (fit.posted_rate / fit.distance).groupby([fit.equipment, band(fit.distance)], observed=True).median()
    preds["baseline"] = ref.reindex(pd.MultiIndex.from_arrays([te_all.equipment, band(te_all.distance)])).values * te_all.distance.values
    cmask = ~te_all.bad_label.values
    report["holdout_october"] = {
        k: {"clean": {a: round(b, 3) for a, b in models.metrics(te_all.posted_rate[cmask], v[cmask]).items()},
            "all_rows": {a: round(b, 3) for a, b in models.metrics(te_all.posted_rate, v).items()}}
        for k, v in preds.items()}
    # ---- model choice: the blend ships only if it beats the best single model on BOTH the tuning folds
    # (out-of-fold) and the October holdout. Otherwise the simpler single model ships (Occam's razor).
    best_single = min(NAMES, key=lambda n: report["oof_MAE"][n])
    ho = lambda k: report["holdout_october"][k]["clean"]["MAE"]
    use_blend = report["oof_MAE"]["blend"] < report["oof_MAE"][best_single] - 0.01 and ho("blend") < ho(best_single)
    chosen = "blend" if use_blend else best_single
    final_w = weights if use_blend else {n: float(n == best_single) for n in NAMES}
    report["chosen_model"] = chosen
    report["final_weights"] = final_w
    print("chosen model:", chosen)
    report["holdout_october_extra"] = {
        "R2_log_rpm": {k: round(r2_log_rpm(te_all.posted_rate[cmask], v[cmask], te_all.distance.values[cmask]), 3)
                       for k, v in preds.items()},
        "bootstrap": day_bootstrap(te, preds[chosen][cmask], preds["baseline"][cmask]),
        "bias_pct": round(float(np.mean(np.log(preds[chosen][cmask] / te.posted_rate.values)) * 100), 2),
    }
    # December is two months past the last label. Same October, but trained only through August (September
    # skipped), so the gap matches the December forecast.
    fit2 = clean[clean.date <= "2025-08-31"]
    single = best_single  # the blend is ~one model anyway; this check is about the time gap, not the mix
    m2 = fit_fixed(single, fit2, cfg[single]["params"], cfg[single]["rounds"])
    p2 = models.to_rate(m2.predict(te[FEATS].astype(float)), te.distance)
    report["holdout_october_extra"]["two_months_ahead"] = {
        "train": "2025-01-01 to 2025-08-31", "test": "2025-10-01 to 2025-10-31",
        **{a: round(b, 3) for a, b in models.metrics(te.posted_rate, p2).items()},
        "bias_pct": round(float(np.mean(np.log(p2 / te.posted_rate.values)) * 100), 2)}
    print("october extra", report["holdout_october_extra"])
    segment_errors(te, preds[chosen][cmask]).to_csv(OUT / "holdout_segment_errors.csv", index=False)
    te_all[["load_id", "date", "pickup", "delivery", "distance", "equipment", "posted_rate", "bad_label"]].assign(
        **{f"pred_{k}": np.round(v, 2) for k, v in preds.items()}).to_csv(OUT / "holdout_predictions.csv", index=False)

    # quantile band, coverage on the holdout
    qparams, q_half_life = models.split_params({k: v for k, v in cfg["lgb"]["params"].items() if k != "objective"})
    def fit_q(df, alpha, rounds):
        return models.fit_lgb(df[FEATS].astype(float), models.target(df),
                              params=qparams | {"objective": "quantile", "alpha": alpha, "n_estimators": int(rounds)},
                              weight=models.recency_weights(df.date, df.date.max(), q_half_life))
    q_rounds = max(300, int(cfg["lgb"]["rounds"] * 0.6))
    lo = models.to_rate(fit_q(fit, 0.1, q_rounds).predict(te[FEATS].astype(float)), te.distance)
    hi = models.to_rate(fit_q(fit, 0.9, q_rounds).predict(te[FEATS].astype(float)), te.distance)
    report["holdout_p10_p90_coverage"] = round(float(np.mean((te.posted_rate >= lo) & (te.posted_rate <= hi))), 3)
    print(json.dumps(report["holdout_october"][chosen], indent=1), "coverage", report["holdout_p10_p90_coverage"])

    # ---- 4. final fit on all clean Jan-Oct (rounds scaled for ~11% more data)
    final_val, final_dec, imps = {}, {}, {}
    for n in NAMES:
        m = fit_fixed(n, clean, cfg[n]["params"], cfg[n]["rounds"] * 1.1)
        final_val[n] = models.to_rate(m.predict(va[FEATS].astype(float)), va.distance)
        final_dec[n] = models.to_rate(m.predict(dec[FEATS].astype(float)), dec.distance)
        if n == "lgb":
            m.booster_.save_model(str(MODELS_DIR / "lgb.txt"))
            imps = pd.Series(m.booster_.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
        elif n == "xgb":
            m.save_model(str(MODELS_DIR / "xgb.json"))
        else:
            m.save_model(str(MODELS_DIR / "cat.cbm"))
    val_pred = sum(final_w[n] * final_val[n] for n in NAMES)
    dec_pred = sum(final_w[n] * final_dec[n] for n in NAMES)
    dec_lo = models.to_rate(fit_q(clean, 0.1, q_rounds * 1.1).predict(dec[FEATS].astype(float)), dec.distance)
    dec_hi = models.to_rate(fit_q(clean, 0.9, q_rounds * 1.1).predict(dec[FEATS].astype(float)), dec.distance)

    # ---- 5. write the deliverables exactly as the brief asks
    template = pd.read_csv(data.DATA / "validation_predictions_template.csv")
    sub = template[["load_id"]].merge(pd.DataFrame({"load_id": va.load_id, "predicted_rate": np.round(val_pred, 2)}), on="load_id", how="left")
    assert sub.predicted_rate.notna().all() and len(sub) == 12_000
    sub.to_csv(data.ROOT / "validation_predictions.csv", index=False)

    dec_raw = pd.read_csv(data.DATA / "december_chart_inputs.csv")
    dec_raw["predicted_rate"] = np.round(dec_pred, 2)
    dec_raw.to_csv(data.ROOT / "december_chart_predictions.csv", index=False)
    # the brief's step 4: fill predicted_rate in data/december_chart_inputs.csv itself, so the
    # scorer command from the assessment readme runs as written (data/ is not redistributed,
    # so december_chart_predictions.csv is the copy kept in the repo)
    dec_raw.to_csv(data.DATA / "december_chart_inputs.csv", index=False)
    dec_raw.assign(p10=np.round(dec_lo, 2), p90=np.round(dec_hi, 2), mi_day=dec.mi_day.round(4).values,
                   **{f"pred_{n}": np.round(final_dec[n], 2) for n in NAMES}).to_csv(OUT / "december_detail.csv", index=False)

    imps.round(1).to_csv(OUT / "feature_importance_gain.csv", header=["gain"])
    report["validation_prediction_summary"] = sub.predicted_rate.describe().round(2).to_dict()
    report["december_range"] = [round(float(dec_pred.min()), 2), round(float(dec_pred.max()), 2)]
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print("wrote validation_predictions.csv, december_chart_predictions.csv, data/december_chart_inputs.csv (filled), outputs/metrics.json")


if __name__ == "__main__":
    main()
