# Evaluation pre-registration (EVAL_PLAN)

Registered: 2026-11-29. This file was written and committed before any test data was downloaded or read.
**Once test results have been seen, no one (including an agent) may modify this file.**
Before that, any change must be its own commit, with the reason written in the "Revision log" at the end.

The JSON block at the end holds the parameters the code actually reads. If it disagrees with the text, that is
an error and must be corrected before the test.

## 1. What was already known at registration
- All data and results from 2024-01-01 to 2026-10-31 have been seen (see `docs/results.md`). This period is
  therefore **development data** only. January–October 2026 is no longer called the test, and any conclusion
  based on it is exploratory.
- Data for 2026-11-01 to 11-07 (including prices) appeared in an earlier one-week dataset. The whole of November
  is not used for selection and is not scored; it is used only as training history in the test phase.
- The selection rule was set after the development data had been seen. The rule is tested only by the test
  window.

## 2. Data split
| Use | Dates (settlement date) |
|---|---|
| Development (training, tuning, selection) | 2024-01-01 to 2026-10-31 |
| Unscored buffer | 2026-11-01 to 2026-11-30 |
| **Test (evaluated once only)** | **2026-12-01 to 2027-03-31** |

## 3. Candidates and selection rule
- **Primary scheme: rolling (retrained monthly).** Holdout and cv are exploratory comparisons only and must not
  be used to select models. Rolling was chosen after the results of all three schemes on development data had
  been seen, so it can be tested only by the test window.
- Candidates: seasonal naive, LightGBM, SARIMAX and Chronos-2, each on two targets, price and spread
  (price − 2.0 × known gas price). Parameter grids are as in `models.py` at this commit.
  2.0 is the heat rate (MWh_th/MWh_e), equivalent to 50% efficiency, excluding carbon cost.
- Evaluation: monthly rolling. For each month from 2025-01 to 2026-10, train on all data up to two days before
  the month starts, then forecast that month.
- **Selection metric: mean pinball loss over the 10 quantiles, across every half-hour with a price in these 22
  months (pooled over half-hours, not averaged by month).**
- Rule: the (model, target, parameters) with the lowest mean pinball is the single primary model. A candidate
  with any non-finite forecast is eliminated outright.
  The choice is not switched because a difference is not significant.
- Benchmark: the setting chosen by the same rule within seasonal naive.

## 4. Results under the rule (development data only)
| Role | Model | Target | Parameters | Development pinball |
|---|---|---|---|---:|
| **Primary** | LightGBM | spread | level, num_leaves=15, min_data_in_leaf=500, rounds=500 | 5.653 |
| Benchmark | Seasonal naive | spread | window_days=182, block_hours=4 | 10.873 |

The numbers come from rerunning all candidates after the demand-forecast fill-in (section 5) was added; before
the fill-in, the primary and benchmark were also these two.
The runner-up, Chronos-2 (spread, context_days=170), scores 5.693, only 0.040 behind the primary; the two are
effectively tied. The primary is LightGBM only because the rule takes the minimum.

## 5. Procedure in the test phase
- For each of 2026-12, 2027-01, 02 and 03: retrain on all data up to two days before the month starts and
  forecast that month. Parameters are unchanged.
- For half-hours whose NESO day-ahead demand forecast had not been published by the cutoff, fill in with D-7
  actual demand plus the embedded wind and solar estimate at that time, minus the day-D embedded wind and solar
  forecast (`dataset.demand_fallback`).
- Features, the information boundary (D-1 10:00 UK) and timestamp handling are the same as at this commit. Any
  code change must be listed as a "deviation" with its reason.
- If a data source stops updating or changes format, record it as a deviation. It must not be used as an
  occasion to change the model or parameters.
- Half-hours without a price are not scored.
- Test data is read only after 2027-04-01, for the final evaluation. Every read is written to
  `docs/test_access_log.jsonl`.
- When downloading, discard rows dated after 2026-10-31. Later data may be kept only in `data/locked/`.
- The scripts that download and run the test had **not yet been written** at registration. They must be written
  and committed before test data is read.

## 6. Metrics
- **Primary metric:** mean pinball loss over the test window, primary model versus benchmark.
- Secondary metrics (descriptive only, not used to change conclusions): MAE, CRPS, 80%/90% coverage, battery
  dispatch revenue (specification in `battery.py`).
- Test results for other models may be reported, but must be labelled exploratory and must not be used to
  replace the primary model.

## 7. Eval gate: if any item fails, results must not be written to results.md
1. **This file is frozen:** committed, with no uncommitted changes, and last changed before the first read of
   test data.
2. **Perturbation test (all models, both targets):** changing any data that could not be known at decision time
   must leave forecasts bit-for-bit unchanged (`tests/test_no_lookahead.py`, together with the timestamp
   conversion tests).
3. **Timestamp sensitivity:** move the cutoff for every forecast input selected by publication timestamp 1 hour
   earlier (equivalent to every publication being 1 hour later), rebuild the data and rerun the primary model.
   All of these must hold: the relative change in pinball is no more than 2%; item 5 still passes; and without
   the delay, the saved data tables and forecasts are reproduced.
4. **Quantile monotonicity:** all saved forecasts are finite, and the 10 quantiles do not cross (tolerance
   0.0001 £/MWh).
5. **Block bootstrap:** resample the daily mean pinball difference, primary minus benchmark, 10,000 times in
   circular 7-day blocks, seed 0. The **upper bound of the 95% percentile interval must be below 0**.
- Any other "A beats B" claim in the report must be marked not significant when its interval includes 0.
- **Gate status at registration: item 3 fails.** With the 1-hour delay the primary's pinball goes 5.653 → 5.810
  (+2.79%, threshold 2%). The cause is that the NESO day-ahead demand forecast is published only 15–27 minutes
  before the cutoff, so with the delay it is missing almost every day and only the section 5 fill-in can be
  used. The threshold is unchanged; `docs/results.md` must not be rewritten until the gate passes. The other
  items (2, 4 and 5, including the bootstrap with the delay) pass.

## Machine-readable parameters
```json
{
  "registered": "2026-11-29",
  "development": {"start": "2024-01-01", "end": "2026-10-31"},
  "selection": {"start": "2025-01-01", "end": "2026-10-31", "metric": "mean_pinball", "scheme": "monthly_rolling"},
  "test": {"start": "2026-12-01", "end": "2027-03-31"},
  "primary": {"model": "lightgbm", "target": "spread",
              "config": "target_mode=level;num_leaves=15;min_data_in_leaf=500;rounds=500"},
  "benchmark": {"model": "seasonal_naive", "target": "spread", "config": "window_days=182;block_hours=4"},
  "gate": {"publication_delay_minutes": 60, "max_relative_pinball_change": 0.02,
           "quantile_tolerance": 0.0001, "block_days": 7, "bootstrap_draws": 10000, "seed": 0, "level": 0.95}
}
```

## Revision log
(none)
- 2026-11-30: see "Deviations and amendments (2026-11-30)" below. The text and JSON are unchanged.
- 2026-12-01: the text above the 2026-11-30 amendments, and this log, translated from Chinese into English so
  that readers who do not read Chinese can follow the plan. No change of meaning; the JSON block is
  byte-identical. No test data had been read: the only entry in `docs/test_access_log.jsonl` (2026-11-30) was a
  refused request. The original wording is at commit c540a7d and governs if the two ever differ. Where the
  2026-11-30 amendments say the text above is unchanged, they refer to that original wording.

## Deviations and amendments (2026-11-30)

Recorded before any holdout price exists (the holdout starts 2026-12-01). All text above is unchanged. This
section adds to it and does not replace it.

1. **What this plan pre-registers.** The plan was committed in 2732eb0 at 2026-11-29 20:52:05 UTC. That was
   after every development forecast had been made (the stored forecasts are dated 17:27 to 20:46 UTC that
   day) and after the development results had been seen. Section 1's statement that the plan was written
   before test data was read holds for the holdout only.
   - **Development results** (2024-01-01 to 2026-10-31), including the section 3 selection and the section 4
     table, are **exploratory**.
   - **This plan is a pre-registration only for the holdout**, 2026-12-01 to 2027-03-31.
2. **The primary is computed, not entered by hand.** The `primary` and `benchmark` in the JSON block were
   typed in; no code computed them.
   - From this amendment, `src/power_price_forecast_agent/selection.py` computes both with the section 3 rule
     from the stored forecasts.
   - A new gate check, `selection_matches_plan`, fails if either differs from the JSON. It is added to
     section 7.
   - Run on 2026-11-30, the rule gives the JSON's primary (LightGBM, spread,
     `target_mode=level;num_leaves=15;min_data_in_leaf=500;rounds=500`) and benchmark (seasonal naive,
     spread, `window_days=182;block_hours=4`). 102 candidates, none eliminated.
   - **The primary is not amended. The JSON is unchanged.**
3. **The choice is within noise.**
   - The top two candidates are both LightGBM spread: `num_leaves=15, min_data_in_leaf=500, rounds=500`
     (5.6525) and `num_leaves=63, min_data_in_leaf=500, rounds=200` (5.6590). They differ by 0.0064
     pinball (0.11 %).
   - As section 3 says, the minimum is taken and the choice does not switch for an insignificant gap. No
     tie-break is added; `selection.py` stops with an error on an exact tie.
   - Correction to section 4, whose text is left as written: the runner-up is that LightGBM setting, not
     Chronos-2. Chronos-2 (spread, `context_days=170`) is fifth.
4. **The experiment's per-scheme picks are a secondary analysis.**
   - `experiment.evaluate` picks a setting separately for each model, target and scheme on that scheme's 2025
     validation days. For LightGBM spread under rolling it picks `num_leaves=63, rounds=200`.
   - It also drops a half-hour for every model when any forecast there is non-finite, instead of eliminating
     the candidate.
   - These picks, and everything in `docs/results.md` that ranks them, are secondary. They do not choose the
     primary or the benchmark.
