# Freight rate forecast

**What this is:** my solution to the Spotter Machine Learning Engineer take-home.

**The task:** a truckload freight load has a posted rate (what the shipper pays). We have 48,000 loads with their rates for **January–October 2025**. The goal is to predict the rate of **12,000 loads in November–December 2025**, plus one fixed lane (Lexington → Fort Wayne, Dry Van, 360 mi) for every day of December.

**The answer, in four lines:**

- A blend of two gradient-boosted tree models (XGBoost 85% + CatBoost 15%) predicts the log of the rate per mile.
- On October, a month the model never saw while it was being built, it misses by **$38.63 per load on average (1.7%)**. That is **53% less error** than the usual price-per-mile rule.
- Two columns in the data are traps that look useful but would break a November–December forecast. Both are found, measured and left out (see [The two traps](#3-two-traps)).
- Every check runs forward in time, so the model is never scored on months it trained on.

---

## Start here

You can read every result without running anything.

| If you want to… | Open |
|---|---|
| Read the report (method, validation, results, December chart) | [`outputs/report.pdf`](outputs/report.pdf) |
| See the same report, interactive | [`report/report.html`](report/report.html): download it and open it in a browser. It is one self-contained file and works offline. |
| See the submitted predictions | [`validation_predictions.csv`](validation_predictions.csv) (12,000 rows, `load_id,predicted_rate`) |
| See the December chart made by the provided `score.py` | [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png) |
| Follow every experiment and decision | [`experiments/LOG.md`](experiments/LOG.md) |
| Read the code | Start with [`src/train.py`](src/train.py), then [`src/features.py`](src/features.py) and [`src/data.py`](src/data.py) (see the [map](#repository-map)) |

---

## Results

October holdout: trained on January–September, never used for tuning, scored once.

| Metric | Shipped model | Simple rule\* |
|---|---|---|
| Mean absolute error per load | **$38.63** (95% interval $36.93–41.02) | $81.96 |
| Mean absolute % error | **1.66%** | 3.83% |
| R² on log price per mile | **0.968** | 0.827 |
| Mean bias | −0.15% | |
| Real rates inside the predicted P10–P90 range | 81.5% (target 80%) | |
| **Two months ahead**: trained Jan–Aug, scored on October, the same gap as December | $42.09, bias +0.4% | |

\* Median price per mile for the same equipment and distance band, times the distance.

- **Scope of the scores.** They are on clean labels. With the ~1.4% corrupted labels included, MAE is $99.29 for the model and $142.07 for the simple rule: no model can predict a typo.
- **Intervals.** They resample whole days, 2,000 times, because loads on the same day share the market.
- **Why not plain R².** On dollars every model scores ≈ 0.99, the simple rule included (0.993), because distance alone spreads rates from $200 to $6,700. That number only says long trips cost more. R² on log price per mile takes distance out and separates the models.
- **December, Lexington → Fort Wayne:** $824–843 a load, about 2% below October's real level (~$850). Day to day it swings about 2% with the weekday, Sundays cheapest, the same pattern as real prices.

---

## How it works

### 1. Split: forward in time only

The loads to predict come after the labeled ones, so a random split would let the model learn from the future.

- **Tuning folds.** Hyperparameters were tuned on three expanding-window folds: train through May, June or July, then score the next two months.
- **Early stopping.** It uses the last 30 days of each training window, never the scored months.
- **October holdout.** The search never sees October; it is scored once at the end.
- **Final model.** It is refit on all clean January–October loads.

### 2. Data quality ([`src/data.py`](src/data.py))

| Issue | Rows | What was done |
|---|---|---|
| Corrupted rates: price per mile at 0.2–0.45× or 2.5–4.5× its segment's norm (entry or unit errors) | 677 (1.4%) | Dropped from training only; every score is also reported with them |
| Negative weights (sign flips) | 292 | Absolute value, plus a flag |
| Missing weight / market_index | 300 / 374 | Flag; the tree models handle missing values |
| Distances floored at 70 mi on very short lanes | — | Kept; straight-line miles and circuity added as features |
| Validation loads touching a city never seen in training | 12% | No city-name features; geography enters as coordinates, deltas, bearing, crow-fly miles and circuity |
| December chart rows without coordinates, market_index or quote_signal | 31 | Coordinates from the city table (constant per city); the model uses neither of the other two, so nothing is imputed |

### 3. Two traps

- **`market_index`.**
  - In the training months, it tracks ~70% of the daily rate swing.
  - But it swings ±20% from month to month while rates move ~5%.
  - Forward in time, models that use it under-price August–October by 3–6%; without it the error halves.
  - Excluded. Reproduce: `python -m src.diagnose_market`.
- **`quote_signal`.** It looked like the second-best feature, but it switches meaning by month.
  - Each day, its slope against log(distance) is −0.29, +0.29 or 0.
  - Its correlation with price per mile (after distance and equipment) is +0.95, −0.94 or 0 accordingly.
  - August is the silent state, and **so is every day of November and December**: in the months we forecast, it carries no price information.
  - A first version used it. October looked great ($37), because October's state had been seen before. But the model breaks each time a state first appears: one month ahead, April $310 vs $50 without it, August $107 vs $40.
  - Excluded. Its daily state is computed from inputs only, so it can be monitored. Reproduce: `python -m src.diagnose_quote`.

### 4. Model ([`src/features.py`](src/features.py), [`src/models.py`](src/models.py), [`src/tune.py`](src/tune.py), [`src/train.py`](src/train.py))

- **Target.** log(rate per mile), converted back to dollars.
- **Features.** Distance, geography, equipment, weight, weekday and distance to the nearest holiday.
- **Recency weights.** Without the two traps, no feature tells the model the month's price level, so it learns it from recent months. A load counts half as much for every 30 days of age. The half-life was tuned like any other hyperparameter.
- **Candidates.** LightGBM, XGBoost and CatBoost, each tuned with Optuna on the forward folds, plus a blend weighted on out-of-fold predictions.
- **Selection rule.** The blend ships only if it beats the best single model on both the tuning folds and October. It did, by a small margin: $38.63 vs XGBoost $39.29, CatBoost $39.00, LightGBM $39.91.
- **P10–P90 range.** It comes from LightGBM quantile models, and its coverage was checked on October.

### 5. Experiment log

Every experiment is in [`experiments/results.jsonl`](experiments/results.jsonl) and explained in [`experiments/LOG.md`](experiments/LOG.md).

---

## Run it

**Requirements:** Python 3.11 (developed on 3.11.15), and the assessment files from Spotter, which are not redistributed here.

**1. Set up the environment**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

**2. Add the assessment files**

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
score.py                           # repo root
```

**3. Train, predict and score**

```bash
python -m src.train                # about 20 seconds on a laptop
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m pytest -q                # 13 tests
```

| Command | What it produces |
|---|---|
| `python -m src.train` | October scores in `outputs/metrics.json`, the final models in `models/`, `validation_predictions.csv`, and the December predictions: it fills `predicted_rate` in `data/december_chart_inputs.csv` (step 4 of the assessment) and keeps a copy in `december_chart_predictions.csv` |
| `score.py` | Validates both files and draws `scorer_results/candidate_december.png` |
| `pytest` | Checks the data contract, forward-only folds, no leakage, and the output format |

The run is deterministic: a fresh clone reproduces the committed predictions exactly.

### Optional steps

| To… | Run |
|---|---|
| Redo the hyperparameter search (~25 min per model) | `python -m src.tune --model lgb\|xgb\|cat --minutes 25` |
| Redo the experiments in the log | `python -m src.baselines`, `python -m src.ablations`, `python -m src.diagnose_market`, `python -m src.diagnose_quote` |
| Rebuild the interactive report | `python -m src.report`, after `src.train` and `score.py` |

`src.train` reads the tuned hyperparameters from `experiments/best_params_*.json`, so the search is not needed to reproduce the results.

---

## Repository map

```
README.md                       this file
requirements.txt                pinned dependencies
validation_predictions.csv      submission: 12,000 predictions
december_chart_predictions.csv  copy of the filled data/december_chart_inputs.csv (data/ is not redistributed)
scorer_results/                 chart produced by the provided score.py

src/
  data.py             loading, cleaning rules, corrupted-label flag
  features.py         feature engineering, shared by training and prediction
  models.py           forward folds, target transform, recency weights, metrics, model factories
  pipeline.py         shared data preparation + forward cross-validation
  tune.py             Optuna search per model
  train.py            blend vs single model, October holdout, final fit, deliverables
  baselines.py        first rungs of the model ladder
  ablations.py        one-feature-group-at-a-time experiments
  diagnose_market.py  the market_index finding
  diagnose_quote.py   the quote_signal finding
  report.py           builds report/report.html

tests/          pytest suite
experiments/    LOG.md, results.jsonl, best_params_*.json, Optuna studies, finding files
models/         the trained LightGBM, XGBoost and CatBoost models
outputs/        report.pdf, metrics.json, October predictions, error by segment, December detail, run logs
report/         interactive report (report.html) and its template
data/           empty: put the assessment files here
```

---

## Limitations

- **One holdout month.** October is a single month, and late-year holidays (Thanksgiving, Christmas) never appear in training.
- **No price-level signal for Nov–Dec.** The model carries the level of recent months forward. A market-wide move in December would show up as bias, so monthly bias is the number to watch.
- **No trend extrapolation.** Tree models do not extend trends. Rates were flat from July to October, so this did not cost accuracy here.
- **The corrupted-label rule is a judgment call.** In production, flagged rows should go to a review queue rather than be dropped silently.

## Note on tools

An AI coding agent was used as a pair programmer for the exploratory scripts, search loops and report scaffolding. I set the validation protocol and the guardrails: forward-only folds, a held-out month, one change per experiment, logged results and leakage tests. I made the modelling decisions: the cleaning rule, the target, excluding the market and quote features, recency weighting, and the model selection rule.
