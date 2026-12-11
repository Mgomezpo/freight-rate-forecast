# Freight rate prediction: Spotter ML Engineer assessment

Predicts the posted rate of truckload loads for **November–December 2025** from labeled loads of **January–October 2025**. All validation runs forward in time, with October held out from tuning.

| October holdout (trained Jan–Sep, never used for tuning) | Value |
|---|---|
| Mean absolute error | **$38.63 per load** (95% interval $36.93–41.02) |
| Mean absolute % error | **1.66%** |
| Baseline (median $/mile by equipment × distance band) | $81.96 → **53% less error** (interval 49.5–55.2%) |
| Mean bias | −0.15% |
| R² on log price per mile | 0.968 (baseline 0.827) |
| Real rates inside the predicted P10–P90 range | 81.5% (target 80%) |
| **Two months ahead** (trained Jan–Aug, scored on October: the December gap) | MAE $42.09, MAPE 1.81%, bias +0.4% |

Scores are on clean labels. With the ~1.4% corrupted labels included, MAE is $99.29 for the model and $142.07 for the baseline (see *Data quality*). Intervals resample whole days (2,000 times), because loads on the same day share the market.

**About R².** On dollars every model scores ≈ 0.99, the baseline included (0.993), because distance alone spreads rates from $200 to $6,700. That number says the model knows long trips cost more, nothing about forecasting. R² on log price per mile removes distance and is the one reported.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

# Put the assessment files in place (not redistributed in this repo):
#   data/train_test.csv  data/validation.csv  data/validation_predictions_template.csv
#   data/december_chart_inputs.csv  score.py (repo root)

python -m src.train          # holdout scores, final model, validation_predictions.csv, december_chart_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions december_chart_predictions.csv
python -m pytest -q          # data contract, forward-only folds, no leakage, output format
```

`src.train` reads the tuned hyperparameters in `experiments/best_params_*.json`. To redo the search: `python -m src.tune --model lgb|xgb|cat --minutes 35`. To redo the experiments in the log: `python -m src.baselines`, `python -m src.ablations`, `python -m src.diagnose_market`, `python -m src.diagnose_quote`. To rebuild the report: `python -m src.report`.

## Deliverables

| Brief asks for | Where |
|---|---|
| Solution code, dependencies, run instructions | `src/`, `requirements.txt`, this README |
| `validation_predictions.csv` (`load_id,predicted_rate`, 12,000 rows) | [`validation_predictions.csv`](validation_predictions.csv), validated by `score.py` |
| December predictions | [`december_chart_predictions.csv`](december_chart_predictions.csv); chart from `score.py`: [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png) |
| Report (validation, data split, December chart) | `report/` (interactive HTML) and the PDF |

## Approach

**1. Split: forward in time only.** Validation is the two months after the labeled data, so a random split would let the model learn from the future. Hyperparameters were tuned on three expanding-window folds (train through May, June or July, then score the next two months). Early stopping uses the last 30 days of each training window, never the scored months. **October is a holdout** that the search never sees; it is scored once. The final model is refit on all clean January–October loads.

**2. Data quality** (`src/data.py`):
- **677 corrupted rates (1.4%).** Compared with the median $/mile of its equipment and distance decile, a load's rate forms a tight bell around 1x plus two separate clusters at 0.2–0.45x and 2.5–4.5x: entry or unit errors. Loads outside 0.55x–1.8x are dropped **from training only**. Every score is also reported with them included.
- **292 negative weights** (sign flips) → absolute value, plus a flag. **Missing weight / market_index** → flag; the boosters route NaN.
- **Distances floored at 70 mi** on very short lanes → kept, with straight-line miles and circuity added as features.
- **12% of validation loads touch a city never seen in training**, so there are no city-name features. Geography enters as coordinates, deltas, bearing, crow-fly miles and circuity.
- The **December chart rows** have no coordinates, market_index or quote_signal. Coordinates come from the city table (constant per city across files). The model uses neither of the other two, so nothing is imputed.

**3. Two traps.**
- **`market_index`.** In-sample, the daily market index tracks ~70% of the daily rate swing. But it swings ±20% month to month while rates move ~5%. Forward CV with market features under-prices August–October by 3–6%; without them MAE halves (`experiments/market_trap.json`). A monotone constraint did not fix it. Excluded.
- **`quote_signal`** (`python -m src.diagnose_quote`, `experiments/quote_regime.json`). It switches meaning by month. Each day its slope against log(distance) is −0.29, +0.29 or 0, and its correlation with price per mile (after distance and equipment) is +0.95, −0.94 or 0 accordingly. August is the silent state, and **so is every day of November and December**. The first version used it: October looked great ($37) because October's state had been seen before, but the model breaks when a state first appears (one month ahead: April $310 vs $50 without it, August $107 vs $40), and on the December chart its prediction swung from $791 to $859 with the value imputed for the missing quote. That is why the old chart dropped to ~$790 while real prices sat near $850. Excluded; its daily state is computed from inputs only and belongs on the monitoring list.

**4. Model** (`src/features.py`, `src/models.py`, `src/tune.py`, `src/train.py`). Target: **log(rate per mile)**, converted back to dollars. Features: distance, geography, equipment, weight, weekday and holiday distance. With neither trap, nothing tells the model the month's price level, so it learns it from the past with **recency weights**: the half-life is a tuned hyperparameter, and all three models chose 30 days (shorter values checked, flat between 14 and 30). Candidates: LightGBM, XGBoost and CatBoost, each tuned with Optuna (multivariate TPE + median pruning) on the forward folds. A blend weighted on out-of-fold predictions was also tested. **Selection rule:** the blend ships only if it beats the best single model on both the out-of-fold score and the October holdout; otherwise the simpler model ships. Result: **blend, XGBoost 85% + CatBoost 15%** (holdout MAE $38.63 vs XGBoost $39.29, CatBoost $39.00, LightGBM $39.91; the margin is small, and any of the three would do). The P10–P90 range comes from LightGBM quantile models.

**5. Experiment log.** Every experiment is in `experiments/results.jsonl` and summarised in `experiments/LOG.md` (ablations: corrupted labels in training, without quote_signal, without market, without calendar, objective).

## Repository map

```
src/data.py          loading, cleaning rules, corrupted-label flag
src/features.py      feature engineering (shared by training and inference)
src/models.py        forward folds, target transform, metrics, model factories
src/pipeline.py      shared preparation + forward CV
src/baselines.py     model ladder, first rungs
src/ablations.py     feature ablations
src/diagnose_market.py  the market-index finding
src/diagnose_quote.py   the quote-signal finding (regimes, monthly forward check)
src/tune.py          Optuna search per model
src/train.py         blend vs single, October holdout, final fit, deliverables
src/report.py        builds report/index.html
tests/               pytest suite
experiments/         results.jsonl, LOG.md, best_params_*.json, Optuna studies
outputs/             metrics.json, holdout predictions, segment errors, December detail
models/              saved LightGBM / XGBoost / CatBoost models
```

## Limitations

- October is one holdout month. Late-year holidays (Thanksgiving, Christmas) have no examples in training.
- No feature carries the price level in November–December. The model carries the level of recent months forward; a market-wide move in December would show up as bias. Monthly bias is the number to watch.
- Tree models do not extrapolate trends. Rates were flat from July to October, so this did not cost accuracy here.
- The corrupted-label rule is a judgment call. In production, flagged rows should go to a review queue rather than be dropped silently.

## Note on tools

An AI coding agent was used as a pair programmer for the exploratory scripts, search loops and report scaffolding. I set the validation protocol and the guardrails (forward-only folds, a held-out month, one change per experiment, logged results, leakage tests). I made the modelling decisions: the cleaning rule, the target, excluding the market and quote features, recency weighting, and the model selection rule.
