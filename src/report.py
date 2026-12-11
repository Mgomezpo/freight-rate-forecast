"""Builds report/report.html (self-contained, interactive) from the experiment outputs.
Run after src.train and score.py: python -m src.report   (then export to PDF, see README)."""
from __future__ import annotations

import base64
import json

import numpy as np
import pandas as pd

from . import data, features
from .pipeline import EXP, prepare

ROOT = data.ROOT
OUT = ROOT / "outputs"


def collect():
    tr, va, dec = prepare()
    raw_tr, raw_va = data.load("train_test.csv"), data.load("validation.csv")
    clean = tr[~tr.bad_label]
    cities_tr = set(raw_tr.pickup) | set(raw_tr.delivery)
    new_city = (~raw_va.pickup.isin(cities_tr)) | (~raw_va.delivery.isin(cities_tr))
    lanes_tr = set(raw_tr.pickup + ">" + raw_tr.delivery)

    issues = [
        {"issue": "Corrupted rates (rate per mile 2.5-4.5x or 0.2-0.45x the norm)", "rows": int(tr.bad_label.sum()),
         "fix": "Dropped from training only; still counted in every score"},
        {"issue": "Negative weights (sign errors)", "rows": int((raw_tr.weight < 0).sum()),
         "fix": "Absolute value + flag; magnitudes match the normal range"},
        {"issue": "Missing weight", "rows": int(raw_tr.weight.isna().sum()), "fix": "Left missing + flag; boosters route NaN"},
        {"issue": "Missing market_index", "rows": int(raw_tr.market_index.isna().sum()),
         "fix": "Same-day market mean (feature not used by the final model)"},
        {"issue": "Distances floored at 70 mi on very short lanes", "rows": int((raw_tr.distance == 70).sum()),
         "fix": "Kept; straight-line miles and circuity added as features"},
        {"issue": "Validation loads touching a city never seen in training", "rows": int(new_city.sum()),
         "fix": "No city-name features; the model uses coordinates and distance"},
        {"issue": "quote_signal silent on every Nov-Dec day (and in August)", "rows": int(len(raw_va)),
         "fix": "Kept out of the model; its daily state is monitored (src.diagnose_quote)"},
    ]

    bands = [0, 250, 500, 750, 1000, 1500, 2000, 2500, 3500]
    labels = [f"{a}-{b}" for a, b in zip(bands[:-1], bands[1:])]
    cb = pd.cut(clean.distance, bands, labels=labels)
    rpm = (clean.posted_rate / clean.distance).groupby([clean.equipment, cb], observed=True).median().round(3)
    rpm_series = {eq: [float(rpm.get((eq, l), np.nan)) for l in labels] for eq in ["Dry Van", "Reefer", "Flatbed"]}

    r = tr.posted_rate / tr.distance
    ref = r.groupby([tr.equipment, pd.qcut(tr.distance, 10, labels=False)]).transform("median")
    lr = np.log2(r / ref).clip(-3, 3)
    edges = np.arange(-3, 3.01, 0.25)
    counts, _ = np.histogram(lr, edges)

    results = [json.loads(l) for l in (EXP / "results.jsonl").read_text().splitlines() if l.strip()]
    res = {x["tag"]: x for x in results}
    metrics = json.loads((OUT / "metrics.json").read_text())
    best = {n: json.loads((EXP / f"best_params_{n}.json").read_text()) for n in ["lgb", "xgb", "cat"]}
    trap = json.loads((EXP / "market_trap.json").read_text())
    quote = json.loads((EXP / "quote_regime.json").read_text())
    imp = pd.read_csv(OUT / "feature_importance_gain.csv", index_col=0)["gain"]
    imp = (imp / imp.sum() * 100).round(2)
    seg = pd.read_csv(OUT / "holdout_segment_errors.csv")
    decd = pd.read_csv(OUT / "december_detail.csv")
    png = ROOT / "scorer_results" / "candidate_december.png"

    ho = metrics["holdout_october"]
    ladder = [
        {"name": "Baseline: median $/mile by equipment x distance", "mae": ho["baseline"]["clean"]["MAE"]},
        {"name": "LightGBM tuned", "mae": ho["lgb"]["clean"]["MAE"]},
        {"name": "XGBoost tuned", "mae": ho["xgb"]["clean"]["MAE"]},
        {"name": "CatBoost tuned", "mae": ho["cat"]["clean"]["MAE"]},
        {"name": "Blend", "mae": ho["blend"]["clean"]["MAE"]},
    ]
    cv_ladder = [
        {"name": t, "mae": res[t]["clean_MAE"]} for t in
        ["lgb_default", "lgb_keep_bad_labels", "lgb_no_quote", "lgb_mi7d_monotone", "lgb_no_market_no_calendar", "lgb_l2_no_market"]
        if t in res
    ]
    # Optuna trial histories (one point per completed trial)
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trials, studies = {}, {}
    for n in ["lgb", "xgb", "cat"]:
        st = optuna.load_study(study_name=n, storage=f"sqlite:///{(EXP / f'optuna_{n}.db').as_posix()}")
        studies[n] = st
        pts = [{"i": t.number, "v": round(t.value, 2),
                "f": [round(t.intermediate_values[k], 2) for k in sorted(t.intermediate_values)],
                "p": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in t.params.items()}}
               for t in st.trials if t.state.name == "COMPLETE"]
        pruned_pts = [{"i": t.number, "k": max(t.intermediate_values), "v": round(t.intermediate_values[max(t.intermediate_values)], 2)}
                      for t in st.trials if t.state.name == "PRUNED" and t.intermediate_values]
        pruned = sum(t.state.name == "PRUNED" for t in st.trials)
        trials[n] = {"points": pts, "pruned": pruned, "pruned_pts": pruned_pts, "total": len(st.trials),
                     "best": st.best_trial.number}

    # October holdout: predicted vs actual (sample of clean rows + every corrupted row)
    hp = pd.read_csv(OUT / "holdout_predictions.csv")
    chosen = metrics.get("chosen_model", "blend")
    hp["pred_ship"] = hp[f"pred_{chosen}"]
    samp = pd.concat([hp[~hp.bad_label].sample(1400, random_state=7), hp[hp.bad_label]])
    scatter = [{"a": round(r.posted_rate, 0), "p": round(r.pred_ship, 0), "d": round(r.distance), "e": r.equipment[0],
                "l": f"{r.pickup} → {r.delivery}", "b": int(r.bad_label)} for r in samp.itertuples()]
    hp_c = hp[~hp.bad_label].copy()
    hp_c["ape"] = (hp_c.pred_ship - hp_c.posted_rate).abs() / hp_c.posted_rate * 100
    ape_hist, ape_edges = np.histogram(hp_c.ape.clip(upper=20), np.arange(0, 20.01, 0.5))
    bias_by_day = (np.log(hp_c.pred_ship / hp_c.posted_rate) * 100).groupby(hp_c.date).mean().round(2)

    return {
        "profile": profile(raw_tr, raw_va, tr), "folds": fold_scores(metrics, studies), "tests": tests_summary(),
        "experiments": [{"tag": x["tag"], "note": x.get("note", ""), "clean": x.get("clean_MAE"), "all": x.get("all_MAE"),
                         "broken": bool(x.get("clean_MAE") and x["clean_MAE"] > 500)} for x in results
                        if not x["tag"].startswith("lgb_monthly_forward")],  # different protocol: shown in "The quote trap"
        "features": [{"name": f, "in_model": f not in features.MARKET} for f in features.FEATURES],
        "trials": trials, "scatter": scatter, "ape_hist": ape_hist.tolist(), "ape_edges": ape_edges.round(2).tolist(),
        "ape_median": round(float(hp_c.ape.median()), 2), "ape_p90": round(float(hp_c.ape.quantile(.9)), 2),
        "bias_by_day": [{"d": k, "v": float(v)} for k, v in bias_by_day.items()],
        "fold_scores": res,
        "n_train": len(raw_tr), "n_val": len(raw_va), "n_clean": len(clean),
        "new_city_pct": round(float(new_city.mean() * 100), 1),
        "unseen_lane_pct": round(float((~(raw_va.pickup + ">" + raw_va.delivery).isin(lanes_tr)).mean() * 100), 1),
        "issues": issues, "rpm_labels": labels, "rpm_series": rpm_series,
        "hist_edges": edges.round(2).tolist(), "hist_counts": counts.tolist(),
        "trap": trap, "quote": quote, "ladder": ladder, "cv_ladder": cv_ladder, "metrics": metrics, "best": best,
        "importance": [{"name": k, "pct": float(v)} for k, v in imp.head(12).items()],
        "segments": seg[seg.by == "distance_band"].to_dict("records"),
        "seg_dow": seg[seg.by == "dow"].to_dict("records"), "label_band": list(data.LABEL_RATIO_BAND),
        "seg_equipment": seg[seg.by == "equipment"].to_dict("records"),
        "december": decd[["date", "predicted_rate", "p10", "p90", "mi_day"]].to_dict("records"),
        "lane": decd.iloc[0][["pickup", "delivery", "distance", "equipment", "weight"]].to_dict(),
        "png": base64.b64encode(png.read_bytes()).decode() if png.exists() else "",
        "trend": trend(clean, hp, decd),
    }


def trend(clean, hp, decd):
    """Real price trend for loads like the December lane: same trailer, distance within +-30%,
    weekly median $/mile scaled to the lane's miles. Plus the shipped model's October predictions
    on the same slice and every real load on the lane itself."""
    lane = decd.iloc[0]
    D, eq = float(lane.distance), lane.equipment
    lo, hi = round(D * .7), round(D * 1.3)

    def weekly(df, col):
        d = pd.to_datetime(df.date)
        g = (df[col] / df.distance * D).groupby(d.dt.to_period("W-SUN").dt.start_time)
        return [{"d": k.strftime("%Y-%m-%d"), "v": round(float(v), 2), "n": int(n)}
                for (k, v), n in zip(g.median().items(), g.size())]

    seg = clean[(clean.equipment == eq) & clean.distance.between(lo, hi)]
    hseg = hp[(~hp.bad_label) & (hp.equipment == eq) & hp.distance.between(lo, hi)]
    ln = clean[(clean.pickup == lane.pickup) & (clean.delivery == lane.delivery)]
    mon = (seg.posted_rate / seg.distance * D).groupby(pd.to_datetime(seg.date).dt.month).median()
    return {
        "equipment": eq, "dmin": lo, "dmax": hi, "miles": D, "n_seg": len(seg), "n_oct": len(hseg),
        "weekly": weekly(seg, "posted_rate"), "oct_model": weekly(hseg, "pred_ship"),
        "lane_loads": [{"d": str(r.date)[:10], "v": round(float(r.posted_rate), 2), "eq": r.equipment}
                       for r in ln.itertuples()],
        "monthly": {int(k): round(float(v), 2) for k, v in mon.items()},
    }


def _num_profile(s: pd.Series, bins=32):
    x = s.dropna().astype(float)
    lo, hi = x.quantile(.005), x.quantile(.995)
    counts, edges = np.histogram(x.clip(lo, hi), np.linspace(lo, hi, bins + 1))
    desc = x.describe()
    return {"describe": {k: round(float(v), 4) for k, v in desc.items()},
            "hist": {"edges": [round(float(e), 4) for e in edges], "counts": counts.tolist()},
            "skew": round(float(x.skew()), 3)}


def profile(raw_tr, raw_va, tr):
    """Data description for the report's deep dive: shape, per-feature stats and histograms, missingness."""
    cols = []
    notes = {
        "distance": "Road miles. Floored at 70 on very short lanes.",
        "weight": "Pounds. Has sign-flipped and missing values.",
        "market_index": "Daily market level. Built but kept out of the model.",
        "quote_signal": "Switches meaning by month; silent in Aug, Nov, Dec. Kept out of the model.",
        "posted_rate": "The target, in dollars per load.",
        "rate_per_mile": "Derived: posted_rate / distance. The model learns its log.",
    }
    frame = raw_tr.assign(rate_per_mile=raw_tr.posted_rate / raw_tr.distance)
    for c in ["distance", "weight", "market_index", "quote_signal", "posted_rate", "rate_per_mile"]:
        prof = _num_profile(frame[c])
        cols.append({"name": c, "kind": "number", "note": notes[c],
                     "missing_tr": int(frame[c].isna().sum()),
                     "missing_va": int(raw_va[c].isna().sum()) if c in raw_va else None,
                     "negative_tr": int((frame[c] < 0).sum()), **prof})
    eq = raw_tr.equipment.value_counts()
    eqv = raw_va.equipment.value_counts()
    missing = []
    for c in raw_tr.columns:
        missing.append({"col": c, "tr": int(raw_tr[c].isna().sum()),
                        "va": int(raw_va[c].isna().sum()) if c in raw_va else None})
    month = raw_tr.date.dt.month
    rpm = raw_tr.posted_rate / raw_tr.distance
    return {
        "shape": {"train": list(raw_tr.shape), "validation": list(raw_va.shape),
                  "train_dates": [str(raw_tr.date.min().date()), str(raw_tr.date.max().date())],
                  "val_dates": [str(raw_va.date.min().date()), str(raw_va.date.max().date())],
                  "cities_tr": int(len(set(raw_tr.pickup) | set(raw_tr.delivery))),
                  "cities_va": int(len(set(raw_va.pickup) | set(raw_va.delivery))),
                  "lanes_tr": int((raw_tr.pickup + ">" + raw_tr.delivery).nunique()),
                  "columns": list(raw_tr.columns)},
        "columns": cols,
        "equipment": [{"k": k, "tr": int(eq.get(k, 0)), "va": int(eqv.get(k, 0))} for k in eq.index],
        "missing": missing,
        "monthly": [{"m": int(m), "n": int(n), "rpm": round(float(rpm[month == m].median()), 4)}
                    for m, n in month.value_counts().sort_index().items()],
        "cities": _cities(raw_tr, raw_va),
        "bad_by_month": [{"m": int(m), "pct": round(float(v * 100), 2)}
                         for m, v in tr.bad_label.groupby(tr.date.dt.month).mean().items()],
    }


def _cities(raw_tr, raw_va):
    rows = []
    for name, df in [("tr", raw_tr), ("va", raw_va)]:
        for side in ["pickup", "delivery"]:
            rows.append(df[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1).assign(src=name))
    allc = pd.concat(rows)
    tr_set, va_n = set(raw_tr.pickup) | set(raw_tr.delivery), pd.concat([raw_va.pickup, raw_va.delivery]).value_counts()
    g = allc.groupby("city")[["lat", "lon"]].median()
    return [{"c": c, "lat": round(float(r.lat), 3), "lon": round(float(r.lon), 3), "tr": c in tr_set, "va": int(va_n.get(c, 0))}
            for c, r in g.iterrows()]


def fold_scores(metrics, studies):
    """Per-fold clean MAE per model. Prefers what src.train saved; falls back to the best Optuna trial,
    whose intermediate values are running means over the tuning folds."""
    if "oof_fold_MAE" in metrics:
        return metrics["oof_fold_MAE"] | {"source": "train"}
    from .tune import TUNE_FOLDS
    out = {"folds": [{"train": f"{a} to {b}", "test": f"{c} to {d}"} for a, b, c, d in TUNE_FOLDS],
           "source": "optuna_best_trial"}
    for n, st in studies.items():
        iv = st.best_trial.intermediate_values
        means = [iv[k] for k in sorted(iv)]
        out[n] = [round((k + 1) * m - k * (means[k - 1] if k else 0), 2) for k, m in enumerate(means)]
    return out


def tests_summary():
    import xml.etree.ElementTree as ET
    p = OUT / "pytest.xml"
    if not p.exists():
        return None
    root = ET.parse(p).getroot()
    cases = []
    for tc in root.iter("testcase"):
        status = "failed" if tc.find("failure") is not None or tc.find("error") is not None else (
            "skipped" if tc.find("skipped") is not None else "passed")
        cases.append({"name": tc.get("name"), "status": status, "time": float(tc.get("time", 0))})
    return {"cases": cases, "when": root.find("testsuite").get("timestamp", "")[:16]}


def main():
    d = collect()
    html = (ROOT / "report" / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(d, default=float))
    fonts = (ROOT / "report" / "fonts" / "fonts-vox.css").read_text()
    import re
    fonts = re.sub(r"url\(fonts/([^)]+)\)", lambda m: "url(data:font/woff2;base64," +
                   base64.b64encode((ROOT / "report" / "fonts" / m.group(1)).read_bytes()).decode() + ")", fonts)
    html = html.replace("/*__FONTS__*/", fonts)
    (ROOT / "report" / "report.html").write_text(html, encoding="utf-8")
    print("wrote report/report.html")


if __name__ == "__main__":
    main()
