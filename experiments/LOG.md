# Experiment log

Machine-readable scores: `results.jsonl` (one line per experiment), `best_params_*.json`, `optuna_*.db`, `market_trap.json`, `../outputs/metrics.json`.
Scores are clean MAE in dollars per load unless noted. CV = forward-in-time folds, never shuffled.

## EDA findings

1. **This is a forecast, not interpolation.** Labeled data covers 2025-01-01 → 2025-10-31 (every day present, ~4.8k loads/month). Validation covers 2025-11-01 → 2025-12-31. Validation must only look forward.
2. **Corrupted labels, ~1.4%.** Rate per mile against its equipment × distance-decile median forms a tight bell near 1x, plus two separate clusters at 0.2–0.45x and 2.5–4.5x. These are entry/unit errors. Rule: drop rows outside 0.55x–1.8x from **training only**; scores are always reported on all rows too.
3. **Input errors.** 292 negative weights (sign flips: |w| matches the normal 5k–47.5k range). 300 missing weights, 374 missing market_index. Distances are floored at 70 mi on very short lanes. Coordinates are constant per city and consistent across files.
4. **Market index is a trap.** Daily mean market_index correlates 0.70 with the daily rate residual in-sample. But it swings ±20% month to month while rates move ~5%. Forward CV: with market features the model under-predicts Aug–Oct by 3.1–3.8%; without them, monthly bias is under 0.8% (`market_trap.json`). Nov–Dec sits at the index's yearly low (~0.92), where the trap would hurt most.
5. **Unseen cities.** 8 cities and 12.1% of validation loads appear only in validation; 12.2% of validation lanes are new. So: no city-name features. Geography goes in as coordinates, deltas, bearing, crow-fly miles and circuity.
6. **Structure.** $/mile falls steeply with distance (fixed costs). Reefer > Flatbed > Dry Van. A ~2% weekday swing (peaks Wed/Thu).
7. **December chart rows lack market_index, quote_signal and coordinates.** Coordinates are filled from the city table. The final model uses neither market_index nor quote_signal, so nothing else is imputed.
8. **quote_signal is a trap too (found 2026-12-11, `src/diagnose_quote.py`, `quote_regime.json`).** It looked weak alone (ρ≈0.1) but strong in the model. Per day, its slope on log(distance) sits at −0.29 (Jan–Mar, Jun, Sep), +0.29 (Apr, May, Jul, Oct) or 0 (Aug). After removing distance and equipment, its correlation with log $/mile is +0.95 in the falling months, −0.94 in the rising months and 0.00 in August, where its noise also doubles. **Every Nov–Dec day is in the August state**: in the months we forecast it carries no price information. One-month-ahead with a fixed LightGBM, the quote breaks the model each time a state first appears (April $310 vs $50 without; August $107 vs $40). The October holdout ($37 with it) looked good only because October's state had been seen before. On the December chart rows the old model swung $791–$859 depending on the value imputed for the missing quote. **Decision: quote_signal out.** Its daily state is computed from inputs only and goes on the monitoring list.
9. **Without the quote, the model needs recency.** No remaining feature carries the month's price level, so the model learns it from the past. Recency weights (half-life tuned as a hyperparameter) let it follow recent months; one-month-ahead errors without the quote follow price-level shifts (May −5%, June −8% bias with equal weights).

## Model ladder (LightGBM, forward CV on Jul–Oct test months)

| # | Change | clean MAE | Verdict |
|---|---|---|---|
| 0 | Baseline: median $/mi by equipment × distance band | ≈ $137 (all rows) | floor |
| 1 | LightGBM, all features incl. market | $83.4 | |
| 2 | + train on corrupted labels too | $84.1 | drop them |
| 3 | − quote_signal | $97.1 | kept at the time; reversed by finding 8 (this row mixes August into the test months and uses equal weights) |
| 4 | − market features | **$61.4** | **drop market** |
| 5 | market level with a monotone (+) constraint | $81.3 | does not rescue it |
| 6 | − market, − calendar (dow, holiday distance) | $62.3 | keep calendar |
| 7 | − market, L2 objective instead of Huber | $61.1 | L2 is fine once labels are clean |
| 8 | XGBoost / CatBoost, same features, untuned | $62.0 / $60.5 | all three are close → blend |

## Tuning
Optuna TPE (multivariate, 12 random start-up trials) + median pruning. Each model is searched separately in parallel, on 3 expanding folds with test months Jun–Sep. October is a holdout that tuning never touches. Search spaces are in `src/tune.py`. The best params and tree counts are in `best_params_*.json`.

**Round 2 (2026-12-11), after finding 8:** features without quote_signal, new studies (round 1 studies and outputs are in `archive/pre-quote-fix-2026-12-11/`), 25 minutes per model, plus `half_life` ∈ {none, 120, 90, 60, 45, 30} days as a searched parameter. All three chose 30 days. Because 30 was the edge, shorter values were checked with the tuned params: LightGBM 21 d $82.2, 14 d $80.5, 7 d $85.3 vs 30 d $79.9; XGBoost 21 d $76.0, 14 d $75.6, 7 d $78.9 vs 30 d $76.6. Flat between 14 and 30 days (shorter helps the Jun–Jul fold, hurts Aug–Sep), so 30 stays. CV MAE ≈ $76–80 is higher than October's because every fold tests two months and includes a level shift.

## Final
The blend weights come from a simplex grid on out-of-fold predictions from the tuning folds. Holdout and final numbers are in `../outputs/metrics.json` and the README.

Round 2 result: blend of XGBoost 85% + CatBoost 15% ships (out-of-fold $76.66 vs XGBoost $76.71; October $38.63 vs XGBoost $39.29, so it passes both conditions of the rule, by a small margin). October clean MAE $38.63, 95% day-bootstrap interval $36.93–41.02, 53% below baseline (interval 49.5–55.2%), bias −0.15%, R² on log $/mile 0.968 (baseline 0.827). Two months ahead (XGBoost, trained through August, scored on October) $42.09, bias +0.4%. P10–P90 coverage 81.5%. December chart $824–843.
