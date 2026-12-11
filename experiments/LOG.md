# Experiment log

Machine-readable scores: `results.jsonl` (one line per experiment), `best_params_*.json`, `optuna_*.db`, `market_trap.json`, `../outputs/metrics.json`.
Scores are clean MAE in dollars per load unless noted. CV = forward-in-time folds, never shuffled.

## EDA findings

1. **This is a forecast, not interpolation.** Labeled data covers 2025-01-01 → 2025-10-31 (every day present, ~4.8k loads/month). Validation covers 2025-11-01 → 2025-12-31. Validation must only look forward.
2. **Corrupted labels, ~1.4%.** Rate per mile against its equipment × distance-decile median forms a tight bell near 1x, plus two separate clusters at 0.2–0.45x and 2.5–4.5x. These are entry/unit errors. Rule: drop rows outside 0.55x–1.8x from **training only**; scores are always reported on all rows too.
3. **Input errors.** 292 negative weights (sign flips: |w| matches the normal 5k–47.5k range). 300 missing weights, 374 missing market_index. Distances are floored at 70 mi on very short lanes. Coordinates are constant per city and consistent across files.
4. **Market index is a trap.** Daily mean market_index correlates 0.70 with the daily rate residual in-sample. But it swings ±20% month to month while rates move ~5%. Forward CV: with market features the model under-predicts Aug–Oct by 3.1–3.8%; without them, monthly bias is under 0.8% (`market_trap.json`). Nov–Dec sits at the index's yearly low (~0.92), where the trap would hurt most.
5. **Unseen cities.** 8 cities and 12.1% of validation loads appear only in validation; 12.2% of validation lanes are new. So: no city-name features. Geography goes in as coordinates, deltas, bearing, crow-fly miles and circuity.
6. **Structure.** $/mile falls steeply with distance (fixed costs). Reefer > Flatbed > Dry Van. A ~2% weekday swing (peaks Wed/Thu). `quote_signal` is weak alone (ρ≈0.1) but helps the model.
7. **December chart rows lack market_index, quote_signal and coordinates.** Coordinates are filled from the city table. quote_signal is set to its December median from validation.csv, so the chart isolates the date effect.

## Model ladder (LightGBM, forward CV on Jul–Oct test months)

| # | Change | clean MAE | Verdict |
|---|---|---|---|
| 0 | Baseline: median $/mi by equipment × distance band | ≈ $137 (all rows) | floor |
| 1 | LightGBM, all features incl. market | $83.4 | |
| 2 | + train on corrupted labels too | $84.1 | drop them |
| 3 | − quote_signal | $97.1 | keep it |
| 4 | − market features | **$61.4** | **drop market** |
| 5 | market level with a monotone (+) constraint | $81.3 | does not rescue it |
| 6 | − market, − calendar (dow, holiday distance) | $62.3 | keep calendar |
| 7 | − market, L2 objective instead of Huber | $61.1 | L2 is fine once labels are clean |
| 8 | XGBoost / CatBoost, same features, untuned | $62.0 / $60.5 | all three are close → blend |

## Tuning
Optuna TPE (multivariate, 12 random start-up trials) + median pruning. Each model is searched separately in parallel, on 3 expanding folds with test months Jun–Sep. October is a holdout that tuning never touches. Search spaces are in `src/tune.py`. The best params and tree counts are in `best_params_*.json`.

## Final
The blend weights come from a simplex grid on out-of-fold predictions from the tuning folds. Holdout and final numbers are in `../outputs/metrics.json` and the README.
