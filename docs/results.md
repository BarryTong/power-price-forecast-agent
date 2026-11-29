# Day-ahead GB power price forecasting: cross-validation, rolling training and spread target

Run of 2026-11-29. Target: GB half-hourly Market Index Price (Elexon MID, APXMIDP), delivery days
2024-01-01 to 2026-10-31. All prices and errors are in £/MWh. Pinball loss, MAE and CRPS are
lower-is-better. The earlier one-split experiment is in [results_v1.md](results_v1.md).

## Summary

| Question | Answer |
|---|---|
| Lowest 2026 error | **Chronos-2**: pinball 6.467, MAE 18.86, CRPS 13.72 |
| Best model fitted on our data, 2026 | **LightGBM on the spread, refitted monthly**: pinball 6.687, MAE 19.57. Its gap to Chronos-2 is not clear of noise |
| Does monthly refitting help? | Yes for LightGBM and SARIMAX, with the setting held fixed. LightGBM on price goes from 11.86 (one fit to 2025) to 7.50 |
| Does the spread target help? | For LightGBM yes, and for SARIMAX in its asinh form. No change for Chronos-2, linear SARIMAX or the naive rule |
| Highest 2026 battery revenue | **SARIMAX spread, rolling**: £1,412,808 (75.1% of perfect foresight). Its lead of £17,340 over Chronos-2 is not clear of noise |

**2025 validation did not reliably pick the 2026 winner.** Taking the lowest validation pinball under
each scheme:

| Scheme | Lowest validation pinball | Validation | 2026 test | Rank on test |
|---|---|---:|---:|---:|
| holdout | LightGBM, price | 4.268 | 11.894 | 5 of 8 |
| cv | Chronos-2, spread | 4.969 | 6.476 | 2 of 8 |
| rolling | LightGBM, price | 4.797 | 7.503 | 5 of 8 |

Only the cross-validation scheme's pick held up. One year of test data cannot show that
cross-validation is the better selection rule in general.

**2026 is no longer an untouched test period.** The design of this run (shared inputs, spread target,
grid ranges) was decided after the first version's 2026 results had been seen. Settings are still
chosen from 2025-or-earlier scores only, but treat the 2026 figures as somewhat optimistic until
confirmed on data after October 2026.

## 1. Checks made before this run

### Same inputs, no future information
- LightGBM, SARIMAX and Chronos-2 get the same inputs: target history, the 11 forecast, lagged-gas
  and holiday columns, a weekend flag and the half-hour of the day. Seasonal naive is a benchmark that uses
  the target history only.
- [tests/test_no_lookahead.py](../tests/test_no_lookahead.py) runs every model on both targets. Changing
  anything not knowable at the decision time, or any column outside the shared set, leaves forecasts
  bit-for-bit unchanged. It also checks the windows: every fit stops at least two days before the first
  day it forecasts, folds are in time order, and no setting is chosen on 2026.
- The tests were checked by planting three leaks (a price lag using D-1, Chronos history to the end of
  D-1, LightGBM fitted on the forecast days). Each was caught.
- Four weaknesses in the first version were closed: fitting ran up to the day before the first forecast
  day; LightGBM stopped training early using the block it was then scored on; Chronos-2 inputs were
  filled backwards from later values; SARIMAX scaling used fixed training-period constants.

### NESO timestamps
NESO's publication stamps are **UK clock time until June 2026 and UTC only after that**. The embedded
wind and solar inputs were corrected (13,635 and 13,337 half-hours). The old reading was conservative,
not leaking. Evidence and saved test output are in the [README](../README.md#neso-timestamp-check).

## 2. Setup

### Data
| Period | Priced half-hours | Mean price | Price std dev | Max price | Negative | Mean gas £/MWh_th | Mean spread | Spread std dev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2024 | 17,567 | 71.4 | 31.2 | 605 | 495 | 28.5 | 14.3 | 29.2 |
| 2025 | 17,509 | 79.9 | 40.3 | 1353 | 488 | 30.5 | 18.8 | 38.1 |
| 2026 Jan-Oct (test) | 14,580 | 107.6 | 46.7 | 561 | 349 | 44.8 | 18.0 | 42.7 |

Spread = price − 2 × lagged gas price (`known_gas_sap_gbp_per_mwh_th`). 2026 is much dearer than
the calibration years, which matters for any model that cannot extrapolate.

### Information boundary
Day D is forecast at **D-1 10:00 UK**. The target history runs to D-2, plus D-1 periods ending by 08:00.
Forecast inputs are the latest version published by then; the gas price is the newest value published by then.

### Targets, models and scores
- **price** is forecast directly. **spread** forecasts are converted back to price by adding the same
  known gas term, so both are scored in £/MWh of power. The gas price stays an input in both cases.
- **Seasonal naive:** same half-hour on D-7, quantiles from its recent errors. **LightGBM:** one tree model
  per quantile. **SARIMAX:** one daily regression with seasonal ARIMA errors for each half-hour.
  **Chronos-2:** pretrained `amazon/chronos-2`; only the history length is chosen, weights are not trained.
- Quantiles 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95.
- **MAE** of the median; **pinball** averaged over the 10 quantiles; **CRPS** from the quantile function
  (linear between quantiles, flat beyond 0.05 and 0.95, so tails are understated); **bias** = median
  forecast minus actual; **cover** = share of actuals inside the 0.1–0.9 and 0.05–0.95 bands.
- All models are scored on the same half-hours: every one with a price (31,668 in cross-validation,
  17,509 in rolling validation, 14,580 in the 2026 test).

## 3. Evaluation schemes and how settings were chosen

| Scheme | Settings chosen on | 2026 forecast with |
|---|---|---|
| holdout | Jul–Dec 2025, fitted on Jan 2024–Jun 2025 | the same frozen fit |
| cv | 10 folds over 2024–2025, each 66 days, fitted on everything before | one fit on 2024–2025 |
| rolling | the 12 months of 2025, fitted on everything before each month | refit every month |

**Criterion:** the lowest mean pinball loss on the scheme's own validation days, chosen separately for
each model, target and scheme. Pinball was used because it scores the whole forecast distribution.

Validation numbers of different schemes cover different days, so compare them only within a scheme.
Each chosen setting's validation score is the best of its grid, so it flatters that model, more so for
LightGBM (32 settings per target) than for Chronos-2 (3).

### Chosen settings
| Model | Target | holdout | cv | rolling |
|---|---|---|---|---|
| Chronos-2 | price | 170 days of history | 170 days of history | 170 days of history |
| Chronos-2 | spread | 170 days of history | 170 days of history | 170 days of history |
| LightGBM | price | level, 63 leaves, min 500, 100 trees | level, 15 leaves, min 500, 500 trees | level, 15 leaves, min 500, 500 trees |
| LightGBM | spread | level, 15 leaves, min 500, 200 trees | level, 15 leaves, min 100, 200 trees | level, 63 leaves, min 500, 200 trees |
| SARIMAX | price | (1,0,0)x(1,0,0,7), asinh, empirical errors | (1,0,0)x(1,0,0,7), linear, empirical errors | (1,0,0)x(1,0,0,7), asinh, empirical errors |
| SARIMAX | spread | (1,0,0)x(1,0,0,7), asinh, gaussian errors | (1,0,0)x(1,0,0,7), linear, empirical errors | (1,0,0)x(1,0,0,7), asinh, empirical errors |
| Seasonal naive | price | 182-day error window, all hours pooled | 182-day error window, 4-hour blocks | 182-day error window, 4-hour blocks |
| Seasonal naive | spread | 182-day error window, all hours pooled | 182-day error window, 4-hour blocks | 182-day error window, 4-hour blocks |

- Several choices sit at the edge of their grid: Chronos-2 history (longest tried), the naive error window
  (longest tried), LightGBM minimum leaf size of 500 (largest tried) and 100 trees in the holdout price
  setting (fewest tried). Wider grids might do slightly better.
- SARIMAX fits that did not converge: 65 of 6,528 for price, 65 of 6,528 for spread. Fits falling back to a simpler model: 0.
- Chronos-2 and the naive rule have nothing to fit, so their forecasts for a given setting are identical
  under all three schemes.

Every setting tried is listed in the appendix.

## 4. Cross-validation, 2024–2025

The folds are time-ordered: no fold is fitted on later data. The first block of days (to 2024-03-11) is
only ever used for fitting.

### Validation scores of the chosen settings
| Model | Target | MAE | Pinball | CRPS | Bias | 80% cover | 90% cover |
|---|---|---:|---:|---:|---:|---:|---:|
| Chronos-2 | spread | 14.32 | 4.969 | 10.53 | +2.0 | 83% | 93% |
| Chronos-2 | price | 14.39 | 4.993 | 10.58 | +1.6 | 83% | 92% |
| LightGBM | spread | 14.38 | 5.015 | 10.65 | −2.4 | 67% | 78% |
| LightGBM | price | 14.79 | 5.161 | 10.98 | −3.2 | 64% | 75% |
| SARIMAX | price | 16.89 | 6.043 | 12.77 | −3.2 | 67% | 78% |
| SARIMAX | spread | 16.91 | 6.049 | 12.79 | −3.2 | 67% | 78% |
| Seasonal naive | spread | 25.81 | 9.474 | 19.96 | +0.1 | 77% | 88% |
| Seasonal naive | price | 25.98 | 9.538 | 20.10 | +0.1 | 78% | 87% |

### Pinball by fold, price target
| Fold | Validation days | Fit ends | Mean price | Chronos-2 | LightGBM | SARIMAX | Seasonal naive |
|---|---|---|---:|---:|---:|---:|---:|
| 01 | 2024-03-12 to 2024-05-16 | 2024-03-10 | 58.3 | 4.75 | 5.68 | 8.36 | 8.43 |
| 02 | 2024-05-17 to 2024-07-21 | 2024-05-15 | 70.5 | 4.44 | 5.02 | 6.84 | 7.98 |
| 03 | 2024-07-22 to 2024-09-25 | 2024-07-20 | 68.3 | 4.45 | 4.60 | 5.27 | 9.61 |
| 04 | 2024-09-26 to 2024-11-30 | 2024-09-24 | 87.3 | 4.58 | 5.66 | 5.48 | 7.78 |
| 05 | 2024-12-01 to 2025-02-04 | 2024-11-29 | 101.5 | 8.15 | 8.29 | 8.07 | 16.41 |
| 06 | 2025-02-05 to 2025-04-11 | 2025-02-03 | 91.0 | 4.77 | 4.39 | 5.10 | 8.73 |
| 07 | 2025-04-12 to 2025-06-16 | 2025-04-10 | 71.3 | 5.20 | 4.67 | 5.37 | 8.52 |
| 08 | 2025-06-17 to 2025-08-21 | 2025-06-15 | 74.4 | 4.19 | 4.39 | 5.17 | 9.36 |
| 09 | 2025-08-22 to 2025-10-26 | 2025-08-20 | 70.5 | 5.65 | 5.06 | 5.76 | 11.55 |
| 10 | 2025-10-27 to 2025-12-31 | 2025-10-25 | 74.2 | 3.75 | 3.85 | 5.00 | 7.00 |
| **mean** |  |  |  | **4.99** | **5.16** | **6.04** | **9.54** |
| std dev |  |  |  | 1.22 | 1.24 | 1.26 | 2.71 |

### Pinball by fold, spread target
| Fold | Validation days | Fit ends | Mean price | Chronos-2 | LightGBM | SARIMAX | Seasonal naive |
|---|---|---|---:|---:|---:|---:|---:|
| 01 | 2024-03-12 to 2024-05-16 | 2024-03-10 | 58.3 | 4.73 | 5.24 | 8.45 | 8.40 |
| 02 | 2024-05-17 to 2024-07-21 | 2024-05-15 | 70.5 | 4.36 | 4.85 | 6.82 | 8.06 |
| 03 | 2024-07-22 to 2024-09-25 | 2024-07-20 | 68.3 | 4.53 | 4.59 | 5.27 | 9.74 |
| 04 | 2024-09-26 to 2024-11-30 | 2024-09-24 | 87.3 | 4.63 | 4.62 | 5.49 | 7.91 |
| 05 | 2024-12-01 to 2025-02-04 | 2024-11-29 | 101.5 | 7.87 | 7.93 | 8.07 | 15.94 |
| 06 | 2025-02-05 to 2025-04-11 | 2025-02-03 | 91.0 | 4.73 | 4.48 | 5.10 | 8.33 |
| 07 | 2025-04-12 to 2025-06-16 | 2025-04-10 | 71.3 | 5.28 | 4.67 | 5.37 | 8.51 |
| 08 | 2025-06-17 to 2025-08-21 | 2025-06-15 | 74.4 | 4.13 | 4.44 | 5.17 | 9.67 |
| 09 | 2025-08-22 to 2025-10-26 | 2025-08-20 | 70.5 | 5.65 | 5.28 | 5.76 | 11.29 |
| 10 | 2025-10-27 to 2025-12-31 | 2025-10-25 | 74.2 | 3.77 | 4.04 | 5.00 | 6.89 |
| **mean** |  |  |  | **4.97** | **5.02** | **6.05** | **9.47** |
| std dev |  |  |  | 1.15 | 1.09 | 1.28 | 2.58 |

### Why SARIMAX chose the linear form here
The asinh price transform blew up on the two shortest fits, which dominates a mean over folds:

| Target | Fold 1 asinh | Fold 1 linear | Fold 2 asinh | Fold 2 linear | Folds 3-10 asinh | Folds 3-10 linear |
|---|---:|---:|---:|---:|---:|---:|
| price | 570.54 | 8.36 | 1.6e+04 | 6.84 | 5.61 | 5.65 |
| spread | 1.7e+03 | 8.45 | 5.3e+05 | 6.82 | 5.30 | 5.65 |

On folds 3–10 asinh was slightly better. Choosing the linear form is still the safer call, given that asinh
also produced extreme forecasts in 2026 (section 8). With the linear form, the price and spread targets give
almost the same forecasts, because the gas price is already a regressor.

## 5. Rolling training

Each month is forecast from a fit on all data up to two days before it starts, so each calibration has one
more month than the last. Settings are those chosen on the 2025 months. Cells show **pinball / MAE**.

### Validation months, 2025: price target
| Month | Fit ends | Mean price | Chronos-2 | LightGBM | SARIMAX | Seasonal naive |
|---|---|---:|---:|---:|---:|---:|
| 2025-01 | 2024-12-30 | 114.1 | 8.99 / 22.6 | 8.57 / 22.1 | 9.19 / 24.3 | 17.42 / 43.3 |
| 2025-02 | 2025-01-30 | 102.6 | 4.22 / 12.5 | 3.82 / 11.1 | 5.15 / 14.7 | 9.01 / 25.7 |
| 2025-03 | 2025-02-27 | 89.7 | 4.24 / 12.7 | 4.09 / 12.1 | 4.29 / 12.7 | 7.89 / 21.8 |
| 2025-04 | 2025-03-30 | 76.7 | 5.43 / 15.6 | 4.96 / 14.6 | 5.35 / 14.9 | 8.13 / 22.5 |
| 2025-05 | 2025-04-29 | 69.5 | 5.21 / 15.1 | 4.66 / 14.0 | 5.20 / 14.9 | 8.00 / 22.2 |
| 2025-06 | 2025-05-30 | 67.5 | 6.01 / 17.9 | 6.17 / 17.7 | 7.03 / 20.1 | 12.79 / 36.8 |
| 2025-07 | 2025-06-29 | 79.5 | 3.57 / 10.4 | 3.34 / 9.9 | 3.77 / 10.6 | 6.82 / 17.4 |
| 2025-08 | 2025-07-30 | 71.4 | 4.44 / 13.2 | 4.27 / 12.8 | 4.67 / 13.7 | 9.33 / 25.6 |
| 2025-09 | 2025-08-30 | 65.4 | 6.47 / 18.3 | 5.56 / 16.3 | 6.10 / 17.6 | 12.91 / 36.2 |
| 2025-10 | 2025-09-29 | 72.6 | 4.91 / 13.7 | 4.73 / 13.9 | 5.44 / 15.4 | 11.09 / 30.1 |
| 2025-11 | 2025-10-30 | 75.9 | 3.93 / 11.7 | 4.32 / 12.9 | 4.88 / 14.1 | 7.71 / 21.1 |
| 2025-12 | 2025-11-29 | 74.8 | 3.39 / 9.7 | 3.04 / 9.1 | 3.98 / 11.5 | 5.96 / 15.2 |
| **mean of months** |  |  | **5.07 / 14.4** | **4.79 / 13.9** | **5.42 / 15.4** | **9.76 / 26.5** |

### Validation months, 2025: spread target
| Month | Fit ends | Mean price | Chronos-2 | LightGBM | SARIMAX | Seasonal naive |
|---|---|---:|---:|---:|---:|---:|
| 2025-01 | 2024-12-30 | 114.1 | 8.82 / 22.1 | 8.73 / 22.8 | 8.26 / 21.8 | 17.46 / 43.4 |
| 2025-02 | 2025-01-30 | 102.6 | 4.11 / 12.1 | 3.69 / 11.0 | 4.07 / 11.9 | 7.85 / 22.4 |
| 2025-03 | 2025-02-27 | 89.7 | 4.21 / 12.5 | 4.12 / 12.5 | 3.90 / 11.8 | 8.03 / 22.0 |
| 2025-04 | 2025-03-30 | 76.7 | 5.51 / 15.8 | 5.02 / 14.8 | 5.11 / 14.8 | 8.22 / 22.8 |
| 2025-05 | 2025-04-29 | 69.5 | 5.33 / 15.6 | 4.54 / 13.6 | 5.35 / 15.6 | 7.99 / 22.0 |
| 2025-06 | 2025-05-30 | 67.5 | 5.93 / 17.6 | 6.21 / 18.1 | 6.87 / 20.1 | 12.98 / 37.0 |
| 2025-07 | 2025-06-29 | 79.5 | 3.52 / 10.2 | 3.39 / 10.1 | 3.76 / 10.6 | 6.92 / 17.7 |
| 2025-08 | 2025-07-30 | 71.4 | 4.38 / 13.0 | 4.23 / 12.7 | 4.86 / 14.2 | 9.61 / 26.3 |
| 2025-09 | 2025-08-30 | 65.4 | 6.53 / 18.5 | 5.69 / 16.6 | 6.23 / 18.1 | 12.93 / 36.2 |
| 2025-10 | 2025-09-29 | 72.6 | 4.91 / 13.7 | 4.85 / 14.4 | 5.15 / 14.4 | 10.49 / 28.5 |
| 2025-11 | 2025-10-30 | 75.9 | 3.89 / 11.5 | 4.51 / 13.5 | 4.65 / 13.4 | 7.59 / 20.8 |
| 2025-12 | 2025-11-29 | 74.8 | 3.45 / 9.9 | 3.23 / 9.6 | 3.88 / 11.2 | 5.86 / 14.9 |
| **mean of months** |  |  | **5.05 / 14.4** | **4.85 / 14.1** | **5.17 / 14.8** | **9.66 / 26.2** |

### Validation scores over all of 2025
| Model | Target | MAE | Pinball | CRPS | Bias | 80% cover | 90% cover |
|---|---|---:|---:|---:|---:|---:|---:|
| LightGBM | price | 13.87 | 4.797 | 10.21 | −2.6 | 68% | 80% |
| LightGBM | spread | 14.13 | 4.855 | 10.35 | −2.9 | 71% | 82% |
| Chronos-2 | spread | 14.37 | 5.052 | 10.69 | +1.1 | 84% | 93% |
| Chronos-2 | price | 14.44 | 5.069 | 10.74 | +0.8 | 84% | 93% |
| SARIMAX | spread | 14.84 | 5.176 | 10.98 | −3.2 | 74% | 85% |
| SARIMAX | price | 15.36 | 5.417 | 11.49 | −3.0 | 74% | 85% |
| Seasonal naive | spread | 26.17 | 9.666 | 20.33 | +0.1 | 81% | 90% |
| Seasonal naive | price | 26.46 | 9.754 | 20.52 | +0.7 | 80% | 90% |

### Rolled forward, January to October 2026: price target
| Month | Fit ends | Mean price | Chronos-2 | LightGBM | SARIMAX | Seasonal naive |
|---|---|---:|---:|---:|---:|---:|
| 2026-01 | 2025-12-30 | 97.1 | 4.79 / 12.9 | 5.66 / 16.7 | 6.80 / 19.9 | 8.32 / 21.2 |
| 2026-02 | 2026-01-30 | 79.7 | 3.76 / 11.0 | 3.84 / 11.5 | 3.21 / 9.1 | 5.59 / 15.5 |
| 2026-03 | 2026-02-27 | 95.5 | 7.16 / 21.8 | 7.92 / 22.6 | 8.08 / 22.9 | 16.20 / 44.4 |
| 2026-04 | 2026-03-30 | 82.2 | 6.85 / 19.9 | 6.67 / 19.3 | 7.51 / 20.5 | 13.27 / 36.3 |
| 2026-05 | 2026-04-29 | 104.9 | 4.78 / 14.0 | 5.07 / 14.6 | 5.79 / 17.7 | 6.69 / 18.8 |
| 2026-06 | 2026-05-30 | 96.2 | 7.63 / 21.1 | 7.02 / 20.2 | 8.17 / 22.7 | 12.07 / 31.8 |
| 2026-07 | 2026-06-29 | 106.2 | 5.33 / 15.5 | 5.77 / 16.8 | 7.45 / 20.3 | 9.90 / 27.6 |
| 2026-08 | 2026-07-30 | 129.9 | 5.96 / 17.4 | 7.79 / 21.9 | 7.40 / 21.2 | 11.19 / 32.8 |
| 2026-09 | 2026-08-30 | 129.6 | 9.25 / 28.1 | 13.24 / 36.7 | 16.35 / 43.0 | 19.96 / 52.9 |
| 2026-10 | 2026-09-29 | 151.4 | 9.05 / 26.6 | 11.83 / 33.6 | 16.82 / 48.2 | 19.87 / 54.8 |
| **mean of months** |  |  | **6.45 / 18.8** | **7.48 / 21.4** | **8.76 / 24.6** | **12.31 / 33.6** |

### Rolled forward, January to October 2026: spread target
| Month | Fit ends | Mean price | Chronos-2 | LightGBM | SARIMAX | Seasonal naive |
|---|---|---:|---:|---:|---:|---:|
| 2026-01 | 2025-12-30 | 97.1 | 4.62 / 12.3 | 5.63 / 16.8 | 6.35 / 18.8 | 8.23 / 21.1 |
| 2026-02 | 2026-01-30 | 79.7 | 3.72 / 10.8 | 3.45 / 10.2 | 3.19 / 9.0 | 5.37 / 14.3 |
| 2026-03 | 2026-02-27 | 95.5 | 7.35 / 22.3 | 7.42 / 21.9 | 6.65 / 20.0 | 15.92 / 42.6 |
| 2026-04 | 2026-03-30 | 82.2 | 6.76 / 19.4 | 6.49 / 18.8 | 6.53 / 18.8 | 13.62 / 36.9 |
| 2026-05 | 2026-04-29 | 104.9 | 4.56 / 13.1 | 4.67 / 13.8 | 5.10 / 14.8 | 6.68 / 18.9 |
| 2026-06 | 2026-05-30 | 96.2 | 7.75 / 21.4 | 7.19 / 20.7 | 7.45 / 21.1 | 12.69 / 33.4 |
| 2026-07 | 2026-06-29 | 106.2 | 5.42 / 15.9 | 5.51 / 16.5 | 6.19 / 18.7 | 9.90 / 27.6 |
| 2026-08 | 2026-07-30 | 129.9 | 5.86 / 17.2 | 6.20 / 17.9 | 6.96 / 20.7 | 11.20 / 32.5 |
| 2026-09 | 2026-08-30 | 129.6 | 9.42 / 28.5 | 10.94 / 31.3 | 11.25 / 32.4 | 20.15 / 53.2 |
| 2026-10 | 2026-09-29 | 151.4 | 9.19 / 27.2 | 9.20 / 27.2 | 9.69 / 27.8 | 19.12 / 52.6 |
| **mean of months** |  |  | **6.46 / 18.8** | **6.67 / 19.5** | **6.94 / 20.2** | **12.29 / 33.3** |

## 6. 2026 test results, January to October

### All schemes side by side
Cells show **pinball / MAE / CRPS**.

| Model | Target | holdout (frozen to Jun 2025) | cv (one fit to Dec 2025) | rolling (monthly refit) |
|---|---|---:|---:|---:|
| Chronos-2 | price | 6.467 / 18.86 / 13.72 | 6.467 / 18.86 / 13.72 | 6.467 / 18.86 / 13.72 |
| Chronos-2 | spread | 6.476 / 18.86 / 13.73 | 6.476 / 18.86 / 13.73 | 6.476 / 18.86 / 13.73 |
| LightGBM | price | 11.894 / 32.16 / 25.47 | 11.857 / 30.81 / 25.28 | 7.503 / 21.43 / 16.03 |
| LightGBM | spread | 7.627 / 21.78 / 16.22 | 7.421 / 21.55 / 15.76 | 6.687 / 19.57 / 14.22 |
| SARIMAX | price | 13.141 / 36.37 / 27.77 | 8.154 / 22.88 / 17.30 | 8.793 / 24.66 / 18.59 |
| SARIMAX | spread | 7.488 / 21.40 / 15.92 | 8.157 / 22.88 / 17.30 | 6.960 / 20.29 / 14.81 |
| Seasonal naive | price | 12.419 / 33.70 / 26.15 | 12.344 / 33.74 / 26.03 | 12.344 / 33.74 / 26.03 |
| Seasonal naive | spread | 12.389 / 33.39 / 26.02 | 12.323 / 33.43 / 25.92 | 12.323 / 33.43 / 25.92 |

The setting differs between columns, so a column can beat another for that reason too: SARIMAX on price does
better under cv (linear form) than under rolling (asinh form).

### Detail: rolling (monthly refit)
| Model | Target | MAE | Pinball | CRPS | Bias | 80% cover | 90% cover |
|---|---|---:|---:|---:|---:|---:|---:|
| Chronos-2 | price | 18.86 | 6.467 | 13.72 | +2.2 | 83% | 93% |
| Chronos-2 | spread | 18.86 | 6.476 | 13.73 | +3.5 | 82% | 93% |
| LightGBM | spread | 19.57 | 6.687 | 14.22 | −2.9 | 65% | 77% |
| SARIMAX | spread | 20.29 | 6.960 | 14.81 | −3.2 | 65% | 78% |
| LightGBM | price | 21.43 | 7.503 | 16.03 | −7.9 | 57% | 69% |
| SARIMAX | price | 24.66 | 8.793 | 18.59 | +0.1 | 69% | 80% |
| Seasonal naive | spread | 33.43 | 12.323 | 25.92 | +1.0 | 75% | 85% |
| Seasonal naive | price | 33.74 | 12.344 | 26.03 | −1.5 | 75% | 86% |

### Detail: cv (one fit on 2024–2025)
| Model | Target | MAE | Pinball | CRPS | Bias | 80% cover | 90% cover |
|---|---|---:|---:|---:|---:|---:|---:|
| Chronos-2 | price | 18.86 | 6.467 | 13.72 | +2.2 | 83% | 93% |
| Chronos-2 | spread | 18.86 | 6.476 | 13.73 | +3.5 | 82% | 93% |
| LightGBM | spread | 21.55 | 7.421 | 15.76 | −6.9 | 57% | 72% |
| SARIMAX | price | 22.88 | 8.154 | 17.30 | −9.5 | 56% | 69% |
| SARIMAX | spread | 22.88 | 8.157 | 17.30 | −9.5 | 56% | 69% |
| LightGBM | price | 30.81 | 11.857 | 25.28 | −22.4 | 38% | 51% |
| Seasonal naive | spread | 33.43 | 12.323 | 25.92 | +1.0 | 75% | 85% |
| Seasonal naive | price | 33.74 | 12.344 | 26.03 | −1.5 | 75% | 86% |

### Detail: holdout (frozen fit to June 2025)
| Model | Target | MAE | Pinball | CRPS | Bias | 80% cover | 90% cover |
|---|---|---:|---:|---:|---:|---:|---:|
| Chronos-2 | price | 18.86 | 6.467 | 13.72 | +2.2 | 83% | 93% |
| Chronos-2 | spread | 18.86 | 6.476 | 13.73 | +3.5 | 82% | 93% |
| SARIMAX | spread | 21.40 | 7.488 | 15.92 | −6.0 | 59% | 72% |
| LightGBM | spread | 21.78 | 7.627 | 16.22 | −7.4 | 57% | 70% |
| LightGBM | price | 32.16 | 11.894 | 25.47 | −22.4 | 49% | 63% |
| Seasonal naive | spread | 33.39 | 12.389 | 26.02 | +1.0 | 75% | 86% |
| Seasonal naive | price | 33.70 | 12.419 | 26.15 | −1.5 | 75% | 86% |
| SARIMAX | price | 36.37 | 13.141 | 27.77 | +11.7 | 62% | 73% |

### Effect of refitting, with the setting held fixed
2026 pinball for the setting chosen by the rolling scheme:

| Model | Target | Frozen to Jun 2025 | One fit to Dec 2025 | Monthly refit |
|---|---|---:|---:|---:|
| Chronos-2 | price | 6.467 | 6.467 | 6.467 |
| Chronos-2 | spread | 6.476 | 6.476 | 6.476 |
| LightGBM | price | 11.983 | 11.857 | 7.503 |
| LightGBM | spread | 7.660 | 7.425 | 6.687 |
| SARIMAX | price | 13.141 | 10.733 | 8.793 |
| SARIMAX | spread | 7.468 | 7.404 | 6.960 |
| Seasonal naive | price | 12.344 | 12.344 | 12.344 |
| Seasonal naive | spread | 12.323 | 12.323 | 12.323 |

### Holdout-scheme pinball by month
| Month | LightGBM price | LightGBM spread | SARIMAX price | SARIMAX spread | Chronos-2 price |
|---|---:|---:|---:|---:|---:|
| 2026-01 | 6.26 | 6.86 | 8.47 | 7.87 | 4.79 |
| 2026-02 | 3.65 | 4.03 | 4.11 | 3.98 | 3.76 |
| 2026-03 | 8.02 | 7.08 | 8.20 | 6.84 | 7.16 |
| 2026-04 | 6.97 | 6.52 | 7.62 | 6.75 | 6.85 |
| 2026-05 | 6.63 | 4.77 | 5.28 | 4.81 | 4.78 |
| 2026-06 | 8.85 | 7.82 | 8.69 | 7.88 | 7.63 |
| 2026-07 | 10.26 | 6.60 | 8.27 | 7.02 | 5.33 |
| 2026-08 | 15.72 | 7.39 | 8.14 | 7.86 | 5.96 |
| 2026-09 | 23.91 | 13.53 | 23.51 | 11.83 | 9.25 |
| 2026-10 | 27.99 | 11.51 | 48.21 | 9.83 | 9.05 |

### Are the differences larger than noise?
Rolling scheme, daily mean pinball minus that of Chronos-2 on price. Intervals come from resampling whole
weeks; positive means worse than Chronos-2.

| Against Chronos-2 price | Pinball difference | 95% interval | Clear? |
|---|---:|---:|---:|
| Chronos-2, spread | +0.009 | −0.080 to +0.105 | no |
| LightGBM, spread | +0.218 | −0.117 to +0.569 | no |
| SARIMAX, spread | +0.492 | +0.115 to +0.892 | yes |
| LightGBM, price | +1.037 | +0.443 to +1.710 | yes |
| SARIMAX, price | +2.326 | +1.288 to +3.582 | yes |
| Seasonal naive, price | +5.877 | +4.616 to +7.188 | yes |

## 7. Price target against spread target

2026 pinball with the spread target minus with the price target. Negative means the spread target is better.
Each side uses its own chosen setting.

| Model | Scheme | Spread minus price pinball | 95% interval | Clear? |
|---|---|---:|---:|---:|
| Chronos-2 | holdout | +0.009 | −0.080 to +0.105 | no |
| Chronos-2 | cv | +0.009 | −0.080 to +0.105 | no |
| Chronos-2 | rolling | +0.009 | −0.080 to +0.105 | no |
| LightGBM | holdout | −4.272 | −6.072 to −2.651 | yes |
| LightGBM | cv | −4.442 | −6.361 to −2.743 | yes |
| LightGBM | rolling | −0.819 | −1.341 to −0.391 | yes |
| SARIMAX | holdout | −5.650 | −10.799 to −2.000 | yes |
| SARIMAX | cv | +0.003 | −0.001 to +0.007 | no |
| SARIMAX | rolling | −1.834 | −2.945 to −0.990 | yes |
| Seasonal naive | holdout | −0.031 | −0.405 to +0.319 | no |
| Seasonal naive | cv | −0.023 | −0.400 to +0.330 | no |
| Seasonal naive | rolling | −0.023 | −0.400 to +0.330 | no |

- **LightGBM** gains the most. Trees cannot predict beyond the price levels they were fitted on, and 2026
  prices are far higher. Subtracting the gas term moves much of that rise out of what the model must
  predict. The gain shrinks to −0.82 with monthly refits, which also keep up with the level.
- **SARIMAX** gains where the chosen form is asinh (holdout, rolling). In the linear form the two targets are
  the same model written two ways.
- **Chronos-2** already receives the gas price as an input and shows no difference.
- **Seasonal naive** shows no difference: gas moves little within a week.
- The factor 2 was given, not estimated, and no other factor was tried.

## 8. Calibration and extreme forecasts, 2026

### Share of actuals at or below each forecast quantile, rolling scheme
A well calibrated forecast has each share equal to the column heading.

| Model | Target | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | 0.95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chronos-2 | price | 4% | 9% | 20% | 31% | 41% | 50% | 61% | 82% | 92% | 97% |
| Chronos-2 | spread | 5% | 10% | 22% | 33% | 43% | 53% | 63% | 84% | 93% | 97% |
| LightGBM | price | 6% | 9% | 14% | 20% | 27% | 33% | 40% | 55% | 65% | 74% |
| LightGBM | spread | 7% | 11% | 17% | 23% | 30% | 37% | 45% | 63% | 75% | 84% |
| SARIMAX | price | 10% | 13% | 18% | 23% | 29% | 37% | 45% | 68% | 82% | 90% |
| SARIMAX | spread | 6% | 9% | 15% | 21% | 27% | 34% | 42% | 61% | 74% | 83% |
| Seasonal naive | price | 7% | 12% | 23% | 32% | 41% | 49% | 57% | 76% | 87% | 93% |
| Seasonal naive | spread | 7% | 13% | 24% | 34% | 42% | 51% | 59% | 77% | 87% | 93% |

Chronos-2 is close to calibrated. LightGBM and SARIMAX forecasts mostly sit too low in 2026, and their bands are too narrow.

### Highest median forecast
The highest actual price was £561.

| Model | Target | holdout | cv | rolling |
|---|---|---:|---:|---:|
| Chronos-2 | price | £278 | £278 | £278 |
| Chronos-2 | spread | £281 | £281 | £281 |
| LightGBM | price | £128 | £137 | £196 |
| LightGBM | spread | £218 | £215 | £224 |
| SARIMAX | price | £1,985 | £247 | £715 |
| SARIMAX | spread | £299 | £247 | £255 |
| Seasonal naive | price | £561 | £561 | £561 |
| Seasonal naive | spread | £559 | £558 | £558 |

- The frozen SARIMAX asinh price model forecast medians above £600 for 111 half-hours on 10 days,
  up to £1,985. Its back-transform magnifies errors exponentially at high levels. This is why
  its holdout price error is so large.
- LightGBM fitted without 2026 data on price never forecasts far above £137.

## 9. Battery dispatch, January to October 2026

50 MW / 100 MWh battery, 95% efficiency each way, at most 1 cycle a day,
each day starting and ending half full. A mixed-integer programme schedules each day on the **median**
forecast; revenue is settled at the actual price. No fees or degradation cost, and the battery is assumed
not to move the price.

### Revenue
| Forecast used | Target | Scheme | Revenue | Share of perfect | £k per MW | Mean day | Median day | Worst day | Losing days | Cycles/day |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Perfect foresight |  |  | £1,880,142 | 100.0% | 37.6 | £6,185 | £4,623 | £816 | 0 | 1.000 |
| SARIMAX | spread | rolling | £1,412,808 | 75.1% | 28.3 | £4,647 | £3,240 | −£2,290 | 10 | 1.000 |
| Chronos-2 | spread | all | £1,395,468 | 74.2% | 27.9 | £4,590 | £3,133 | −£3,156 | 13 | 1.000 |
| Chronos-2 | price | all | £1,394,116 | 74.1% | 27.9 | £4,586 | £3,251 | −£3,386 | 13 | 1.000 |
| SARIMAX | price | cv | £1,377,698 | 73.3% | 27.6 | £4,532 | £3,338 | −£1,256 | 10 | 1.000 |
| SARIMAX | spread | cv | £1,377,311 | 73.3% | 27.5 | £4,531 | £3,204 | −£1,256 | 11 | 1.000 |
| LightGBM | spread | rolling | £1,370,411 | 72.9% | 27.4 | £4,508 | £3,058 | −£1,522 | 10 | 0.998 |
| SARIMAX | spread | holdout | £1,370,150 | 72.9% | 27.4 | £4,507 | £3,285 | −£4,611 | 8 | 1.000 |
| LightGBM | spread | cv | £1,352,132 | 71.9% | 27.0 | £4,448 | £3,068 | −£1,489 | 11 | 0.997 |
| LightGBM | price | cv | £1,347,958 | 71.7% | 27.0 | £4,434 | £3,113 | −£1,812 | 14 | 0.999 |
| LightGBM | price | rolling | £1,346,870 | 71.6% | 26.9 | £4,430 | £3,048 | −£1,630 | 14 | 0.998 |
| SARIMAX | price | rolling | £1,342,543 | 71.4% | 26.9 | £4,416 | £3,159 | −£1,771 | 11 | 1.000 |
| LightGBM | spread | holdout | £1,325,226 | 70.5% | 26.5 | £4,359 | £3,027 | −£1,468 | 12 | 0.995 |
| SARIMAX | price | holdout | £1,295,367 | 68.9% | 25.9 | £4,261 | £3,080 | −£1,919 | 9 | 1.000 |
| LightGBM | price | holdout | £1,266,884 | 67.4% | 25.3 | £4,167 | £2,856 | −£3,161 | 14 | 0.994 |
| Seasonal naive | price | cv, rolling | £924,173 | 49.2% | 18.5 | £3,040 | £2,234 | −£6,058 | 39 | 1.000 |
| Seasonal naive | spread | cv, rolling | £911,543 | 48.5% | 18.2 | £2,998 | £2,180 | −£6,058 | 41 | 1.000 |
| Seasonal naive | price | holdout | £900,452 | 47.9% | 18.0 | £2,962 | £2,096 | −£6,058 | 41 | 1.000 |
| Seasonal naive | spread | holdout | £899,964 | 47.9% | 18.0 | £2,960 | £2,096 | −£6,058 | 41 | 1.000 |

### Is the best strategy clearly ahead?
Revenue of SARIMAX spread rolling minus each other strategy over the period, with intervals from
resampling whole weeks:

| Compared with the best | Target | Scheme | Revenue gap | 95% interval | Clear? |
|---|---|---|---:|---:|---:|
| Chronos-2 | spread | all | £17,340 | −£32,587 to £71,059 | no |
| Chronos-2 | price | all | £18,691 | −£32,222 to £72,709 | no |
| SARIMAX | price | cv | £35,110 | −£24,496 to £97,646 | no |
| SARIMAX | spread | cv | £35,496 | −£22,676 to £95,636 | no |
| LightGBM | spread | rolling | £42,397 | −£6,993 to £93,679 | no |
| SARIMAX | spread | holdout | £42,658 | −£12,549 to £97,781 | no |
| LightGBM | spread | cv | £60,675 | £8,584 to £115,736 | yes |
| LightGBM | price | cv | £64,850 | £19,170 to £113,252 | yes |
| LightGBM | price | rolling | £65,938 | £18,114 to £114,320 | yes |
| SARIMAX | price | rolling | £70,264 | £29,584 to £114,152 | yes |
| LightGBM | spread | holdout | £87,581 | £29,580 to £149,055 | yes |
| SARIMAX | price | holdout | £117,440 | £41,655 to £203,017 | yes |
| LightGBM | price | holdout | £145,923 | £89,629 to £206,081 | yes |
| Seasonal naive | price | cv, rolling | £488,634 | £385,084 to £599,957 | yes |
| Seasonal naive | spread | cv, rolling | £501,265 | £390,606 to £621,958 | yes |
| Seasonal naive | price | holdout | £512,356 | £406,528 to £623,073 | yes |
| Seasonal naive | spread | holdout | £512,844 | £406,707 to £623,713 | yes |

Selecting the best of 24 strategies on the test period itself overstates its lead.

### Monthly revenue, £ thousand
| Month | Perfect | SARIMAX spread rolling | Chronos-2 price | LightGBM spread rolling | Seasonal naive |
|---|---:|---:|---:|---:|---:|
| 2026-01 | 119.5 | 90.5 | 76.7 | 80.1 | 48.9 |
| 2026-02 | 83.8 | 60.7 | 61.3 | 66.6 | 45.1 |
| 2026-03 | 185.4 | 148.1 | 138.5 | 135.5 | 74.4 |
| 2026-04 | 203.6 | 139.1 | 133.7 | 137.3 | 83.6 |
| 2026-05 | 119.8 | 81.0 | 81.5 | 81.1 | 55.7 |
| 2026-06 | 212.0 | 147.6 | 158.3 | 149.2 | 107.7 |
| 2026-07 | 195.5 | 150.7 | 151.3 | 147.8 | 100.7 |
| 2026-08 | 193.3 | 138.8 | 144.6 | 132.7 | 100.6 |
| 2026-09 | 298.0 | 244.6 | 226.7 | 225.9 | 150.8 |
| 2026-10 | 269.3 | 211.9 | 221.5 | 214.2 | 156.7 |

## 10. Comparison with the first version

Holdout scheme, price target, 2026 test pinball:

| Model | First version | This run |
|---|---:|---:|
| Chronos-2 | 6.386 | 6.467 |
| SARIMAX, frozen | 9.833 | 13.141 |
| LightGBM, frozen | 11.605 | 11.894 |
| Seasonal naive | 12.419 | 12.419 |

The runs are not like for like: inputs, the NESO stamp correction, fit end dates, LightGBM tree selection,
Chronos-2 input filling and SARIMAX scaling all changed together, so differences cannot be attributed to
any one of them.

## 11. Limitations
- The 2026 caveat in the summary.
- One test period of ten months, with a large price rise in it. Rankings may differ in a calmer year.
- NESO stamps record when a forecast was produced, not when it appeared on the portal. The June 2026 switch
  date of the demand-forecast feed is inferred from publish times alone; it does not change which forecast is used.
- Chronos-2 was released after part of the 2024–2025 period. Whether its pretraining data includes any of
  these prices has not been checked.
- Grids are small, and some choices sit at their edges.
- The battery is scheduled on the median only; the other quantiles are not used.

## Appendix: every setting tried

Validation pinball under each scheme, sorted by the rolling column. Very large values are SARIMAX asinh
forecasts that blew up on short fits.

### Seasonal naive
**Target: price**

| Setting | holdout | cv | rolling |
|---|---:|---:|---:|
| 182-day error window, 4-hour blocks | 8.96 | 9.54 | 9.75 |
| 182-day error window, all hours pooled | 8.95 | 9.55 | 9.77 |
| 91-day error window, 4-hour blocks | 8.97 | 9.60 | 9.81 |
| 91-day error window, all hours pooled | 8.98 | 9.62 | 9.84 |
| 56-day error window, 4-hour blocks | 9.05 | 9.71 | 9.92 |
| 56-day error window, all hours pooled | 9.06 | 9.71 | 9.93 |
| 28-day error window, all hours pooled | 9.30 | 9.80 | 10.09 |
| 28-day error window, 4-hour blocks | 9.36 | 9.86 | 10.12 |

**Target: spread**

| Setting | holdout | cv | rolling |
|---|---:|---:|---:|
| 182-day error window, 4-hour blocks | 8.89 | 9.47 | 9.67 |
| 182-day error window, all hours pooled | 8.88 | 9.49 | 9.69 |
| 91-day error window, 4-hour blocks | 8.89 | 9.52 | 9.71 |
| 91-day error window, all hours pooled | 8.90 | 9.54 | 9.74 |
| 56-day error window, 4-hour blocks | 8.98 | 9.64 | 9.82 |
| 56-day error window, all hours pooled | 8.98 | 9.64 | 9.84 |
| 28-day error window, all hours pooled | 9.22 | 9.73 | 9.98 |
| 28-day error window, 4-hour blocks | 9.28 | 9.79 | 10.02 |

### LightGBM
"level" predicts the target directly; "minus week mean" predicts its departure from the trailing-week mean.

**Target: price**

| Setting | holdout | cv | rolling |
|---|---:|---:|---:|
| level, 15 leaves, min 500, 500 trees | 4.35 | 5.16 | 4.80 |
| level, 63 leaves, min 500, 200 trees | 4.30 | 5.17 | 4.81 |
| level, 15 leaves, min 500, 200 trees | 4.30 | 5.17 | 4.83 |
| level, 15 leaves, min 100, 500 trees | 4.36 | 5.20 | 4.83 |
| level, 63 leaves, min 500, 500 trees | 4.40 | 5.18 | 4.83 |
| level, 15 leaves, min 500, 1000 trees | 4.42 | 5.21 | 4.84 |
| level, 15 leaves, min 100, 200 trees | 4.29 | 5.17 | 4.84 |
| level, 63 leaves, min 100, 200 trees | 4.31 | 5.21 | 4.85 |
| level, 15 leaves, min 100, 1000 trees | 4.44 | 5.29 | 4.88 |
| level, 63 leaves, min 500, 1000 trees | 4.50 | 5.25 | 4.91 |
| level, 63 leaves, min 500, 100 trees | 4.27 | 5.34 | 4.95 |
| level, 63 leaves, min 100, 100 trees | 4.28 | 5.28 | 4.95 |
| level, 63 leaves, min 100, 500 trees | 4.48 | 5.34 | 4.96 |
| level, 15 leaves, min 500, 100 trees | 4.33 | 5.38 | 5.02 |
| level, 63 leaves, min 100, 1000 trees | 4.62 | 5.46 | 5.07 |
| level, 15 leaves, min 100, 100 trees | 4.36 | 5.36 | 5.07 |
| minus week mean, 15 leaves, min 100, 500 trees | 4.58 | 5.41 | 5.15 |
| minus week mean, 15 leaves, min 100, 1000 trees | 4.63 | 5.46 | 5.19 |
| minus week mean, 15 leaves, min 100, 200 trees | 4.59 | 5.44 | 5.22 |
| minus week mean, 15 leaves, min 500, 500 trees | 4.52 | 5.46 | 5.22 |
| minus week mean, 63 leaves, min 100, 200 trees | 4.63 | 5.48 | 5.22 |
| minus week mean, 15 leaves, min 500, 1000 trees | 4.56 | 5.50 | 5.24 |
| minus week mean, 63 leaves, min 500, 500 trees | 4.57 | 5.49 | 5.25 |
| minus week mean, 63 leaves, min 500, 200 trees | 4.56 | 5.50 | 5.27 |
| minus week mean, 63 leaves, min 100, 500 trees | 4.73 | 5.56 | 5.28 |
| minus week mean, 15 leaves, min 500, 200 trees | 4.56 | 5.51 | 5.30 |
| minus week mean, 63 leaves, min 500, 1000 trees | 4.65 | 5.54 | 5.31 |
| minus week mean, 63 leaves, min 100, 100 trees | 4.66 | 5.56 | 5.32 |
| minus week mean, 63 leaves, min 100, 1000 trees | 4.84 | 5.65 | 5.38 |
| minus week mean, 63 leaves, min 500, 100 trees | 4.65 | 5.65 | 5.43 |
| minus week mean, 15 leaves, min 100, 100 trees | 4.75 | 5.63 | 5.44 |
| minus week mean, 15 leaves, min 500, 100 trees | 4.72 | 5.69 | 5.51 |

**Target: spread**

| Setting | holdout | cv | rolling |
|---|---:|---:|---:|
| level, 63 leaves, min 500, 200 trees | 4.55 | 5.06 | 4.86 |
| level, 15 leaves, min 500, 500 trees | 4.56 | 5.06 | 4.86 |
| level, 15 leaves, min 100, 200 trees | 4.54 | 5.02 | 4.87 |
| level, 15 leaves, min 500, 200 trees | 4.53 | 5.06 | 4.87 |
| level, 15 leaves, min 100, 500 trees | 4.60 | 5.07 | 4.87 |
| level, 63 leaves, min 500, 500 trees | 4.62 | 5.09 | 4.89 |
| level, 63 leaves, min 100, 200 trees | 4.60 | 5.06 | 4.90 |
| level, 15 leaves, min 500, 1000 trees | 4.62 | 5.11 | 4.91 |
| level, 15 leaves, min 100, 1000 trees | 4.68 | 5.16 | 4.93 |
| level, 63 leaves, min 100, 100 trees | 4.56 | 5.08 | 4.94 |
| level, 63 leaves, min 500, 100 trees | 4.55 | 5.17 | 4.95 |
| level, 63 leaves, min 500, 1000 trees | 4.71 | 5.16 | 4.96 |
| level, 15 leaves, min 500, 100 trees | 4.59 | 5.19 | 5.01 |
| level, 63 leaves, min 100, 500 trees | 4.74 | 5.20 | 5.01 |
| level, 15 leaves, min 100, 100 trees | 4.59 | 5.13 | 5.02 |
| level, 63 leaves, min 100, 1000 trees | 4.86 | 5.32 | 5.11 |
| minus week mean, 15 leaves, min 100, 500 trees | 4.70 | 5.31 | 5.16 |
| minus week mean, 15 leaves, min 100, 200 trees | 4.68 | 5.32 | 5.19 |
| minus week mean, 15 leaves, min 100, 1000 trees | 4.75 | 5.37 | 5.20 |
| minus week mean, 63 leaves, min 100, 200 trees | 4.72 | 5.35 | 5.20 |
| minus week mean, 15 leaves, min 500, 500 trees | 4.66 | 5.38 | 5.23 |
| minus week mean, 63 leaves, min 500, 500 trees | 4.74 | 5.40 | 5.24 |
| minus week mean, 63 leaves, min 500, 200 trees | 4.69 | 5.41 | 5.25 |
| minus week mean, 15 leaves, min 500, 1000 trees | 4.72 | 5.42 | 5.26 |
| minus week mean, 63 leaves, min 100, 500 trees | 4.84 | 5.44 | 5.28 |
| minus week mean, 15 leaves, min 500, 200 trees | 4.68 | 5.42 | 5.28 |
| minus week mean, 63 leaves, min 100, 100 trees | 4.73 | 5.42 | 5.29 |
| minus week mean, 63 leaves, min 500, 1000 trees | 4.82 | 5.45 | 5.31 |
| minus week mean, 63 leaves, min 100, 1000 trees | 4.96 | 5.53 | 5.38 |
| minus week mean, 15 leaves, min 100, 100 trees | 4.81 | 5.50 | 5.39 |
| minus week mean, 63 leaves, min 500, 100 trees | 4.76 | 5.56 | 5.40 |
| minus week mean, 15 leaves, min 500, 100 trees | 4.82 | 5.60 | 5.47 |

### SARIMAX
**Target: price**

| Setting | holdout | cv | rolling |
|---|---:|---:|---:|
| (1,0,0)x(1,0,0,7), asinh, empirical errors | 5.03 | 1.7e+03 | 5.42 |
| (1,0,0)x(1,0,0,7), asinh, gaussian errors | 5.04 | 1.7e+03 | 5.43 |
| (1,0,1)x(1,0,1,7), asinh, empirical errors | 5.71 | 2.7e+17 | 5.46 |
| (1,0,1)x(1,0,1,7), asinh, gaussian errors | 5.70 | 2.8e+17 | 5.47 |
| (1,0,0)x(1,0,0,7), linear, empirical errors | 5.24 | 6.04 | 5.53 |
| (1,0,0)x(1,0,0,7), linear, gaussian errors | 5.50 | 6.12 | 5.76 |
| (1,0,1)x(1,0,1,7), linear, empirical errors | 6.27 | 7.83 | 5.89 |
| (1,0,1)x(1,0,1,7), linear, gaussian errors | 6.16 | 7.78 | 5.99 |

**Target: spread**

| Setting | holdout | cv | rolling |
|---|---:|---:|---:|
| (1,0,0)x(1,0,0,7), asinh, empirical errors | 4.94 | 5.3e+04 | 5.18 |
| (1,0,0)x(1,0,0,7), asinh, gaussian errors | 4.93 | 5.4e+04 | 5.18 |
| (1,0,1)x(1,0,1,7), asinh, gaussian errors | 7.34 | 2.4e+26 | 5.25 |
| (1,0,1)x(1,0,1,7), asinh, empirical errors | 7.34 | 2.4e+26 | 5.26 |
| (1,0,0)x(1,0,0,7), linear, empirical errors | 5.24 | 6.05 | 5.53 |
| (1,0,0)x(1,0,0,7), linear, gaussian errors | 5.50 | 6.13 | 5.76 |
| (1,0,1)x(1,0,1,7), linear, empirical errors | 6.01 | 7.83 | 5.81 |
| (1,0,1)x(1,0,1,7), linear, gaussian errors | 5.97 | 7.81 | 5.94 |

### Chronos-2
**Target: price**

| Setting | holdout | cv | rolling |
|---|---:|---:|---:|
| 170 days of history | 4.44 | 4.99 | 5.07 |
| 56 days of history | 4.60 | 5.08 | 5.21 |
| 14 days of history | 5.01 | 5.48 | 5.59 |

**Target: spread**

| Setting | holdout | cv | rolling |
|---|---:|---:|---:|
| 170 days of history | 4.44 | 4.97 | 5.05 |
| 56 days of history | 4.59 | 5.06 | 5.20 |
| 14 days of history | 5.03 | 5.47 | 5.59 |

## Files
Result tables are in `data/results/` (not tracked by git): `metrics.csv`, `metrics_by_window.csv`,
`metrics_by_month.csv`, `tuning_all.csv`, `fit_comparison.csv`, `quantiles.csv`, `daily_loss.csv`,
`spread_vs_price.csv`, `battery_*.csv` and `predictions/` (2026 quantile forecasts per model, target and scheme).
Reproduce with `uv run python -m power_price_forecast_agent.experiment`, which runs the stages one after
another. Do not run Chronos-2 at the same time as the other models on a 16 GB machine: it runs out of memory.
