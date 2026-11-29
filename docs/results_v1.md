# Day-ahead price forecasting: model comparison

> **Superseded by [results.md](results.md).** This is the first version of the experiment, kept for
> reference. Its inputs, NESO timestamp handling and fit windows have since changed, so the current code does
> not reproduce these numbers.

Target: GB half-hourly Market Index Price (Elexon MID, APXMIDP). Results are from the run of
2026-11-28 on delivery days 2024-01-01 to 2026-10-31.

## Summary

| Question | Answer |
|---|---|
| Best on test (2026) | **Chronos-2**: MAE £18.6/MWh, pinball 6.39, CRPS 13.5 |
| Best on validation (the selection criterion) | **LightGBM**: pinball 4.10, against 4.42 for Chronos-2 |
| Highest battery revenue | **Chronos-2**: £1.41m, 75.0% of perfect foresight |

**The validation choice did not hold up.** Choosing a model by validation pinball loss gives LightGBM,
which then ranked behind Chronos-2 and SARIMAX on every test score. Chronos-2 being best on test is
known only in hindsight. Treating it as the selected model needs confirmation on data after
October 2026, or a selection rule fixed again before re-running.

## 1. Experimental setup

### Data splits

Prices in £/MWh.

| Split | Delivery days | Priced half-hours | Mean | Std dev | 95th pct | Min | Max | Negative | Mean gas £/MWh_th |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 2024-01-01 to 2025-06-30 | 26,243 | 76.4 | 38.4 | 121.1 | -68.7 | 1352.9 | 762 | 30.6 |
| Validation | 2025-07-01 to 2025-12-31 | 8,833 | 73.3 | 28.8 | 107.1 | -102.9 | 287.6 | 221 | 26.5 |
| Test | 2026-01-01 to 2026-10-31 | 14,580 | 107.6 | 46.7 | 185.2 | -58.5 | 560.8 | 349 | 44.8 |

The test period is about £34/MWh dearer than validation on average, and gas is about 70% dearer.

### Information boundary
- Day D is forecast at **D-1 10:00 UK**.
- Realised series (price, volume, imbalance, demand, generation, interconnectors) are used as whole
  days up to D-2, or D-1 half-hours ending by 08:00.
- Forecast series use the latest version published by the decision time.
- Gas price is the newest value published by then (normally the gas day D-3).
- A test changes all realised data after the boundary and checks that day D's LightGBM inputs and
  baseline forecast do not move.

### Inputs

| Group | Variables |
|---|---|
| Realised, lagged | price, traded volume, net imbalance volume, national demand, transmission demand |
| Generation by type, lagged | wind (incl. embedded), solar, gas, nuclear, hydro, pumped storage, other |
| Interconnectors, lagged | Ireland (3 links summed); all others (7 links summed) |
| Weather forecasts | temperature, 100 m wind speed, radiation, each averaged over 5 GB points |
| Market forecasts | national demand, transmission wind, embedded wind, embedded solar, surplus, margin |
| Other | lagged gas price, one bank-holiday flag, calendar terms |

LightGBM uses all of these. SARIMAX uses nine: demand, transmission wind, embedded wind, embedded solar,
surplus, temperature, gas, D-1 morning price and holiday, plus weekend flags. Chronos-2 uses price history
and ten covariates: the six market and weather forecasts SARIMAX uses, wind speed, radiation, gas and holiday.
The seasonal naive model uses price only.

### Models

| Model | How it works | Quantiles come from |
|---|---|---|
| Seasonal naive | Price of the same half-hour on D-7 | Its own recent errors |
| LightGBM | Gradient-boosted trees | One model per quantile |
| SARIMAX | One daily regression with SARIMA errors per half-hour (48 in all), forecasting two steps ahead | Forecast variance and standardised errors |
| Chronos-2 | Pretrained time-series model (`amazon/chronos-2`), used without training | Native model output |

Quantiles: 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95.

### Scores
- **MAE:** mean absolute error of the 0.5 quantile.
- **Pinball loss:** averaged over the 10 quantiles and all half-hours. Lower is better.
- **CRPS:** twice the pinball loss integrated over all probability levels, with the quantile function
  linear between the 10 quantiles and flat beyond 0.05 and 0.95. This understates the tails.
- **Bias:** mean of median forecast minus actual.
- **Coverage:** share of actuals inside the 0.1–0.9 band (target 80%) and 0.05–0.95 band (target 90%).
- All models are scored on the same half-hours: 8,833 in validation and 14,580 in test.

## 2. Tuning and selection

**Criterion:** within each model family, the setting with the **lowest mean pinball loss on validation
(July–December 2025)** was chosen. Parameters were fitted on January 2024 to June 2025 only.
Test data played no part in the choice. Pinball loss was used because it scores the whole set of
quantiles, not only the median.

### Seasonal naive (8 settings)

| Error window (days) | Errors pooled by | Validation pinball |  |
|---|---:|---:|---:|
| 182 | all hours | 8.947 | **chosen** |
| 182 | 4-hour block | 8.956 |  |
| 91 | 4-hour block | 8.970 |  |
| 91 | all hours | 8.979 |  |
| 56 | 4-hour block | 9.054 |  |
| 56 | all hours | 9.060 |  |
| 28 | all hours | 9.297 |  |
| 28 | 4-hour block | 9.357 |  |

The error window barely matters beyond 91 days. The chosen window is the longest tried.

### LightGBM (8 settings)

Fixed: learning rate 0.03, feature fraction 0.8, bagging fraction 0.8 every round, L2 penalty 1.0.
Trees per quantile were set by early stopping on validation (patience 150, at most 4,000).

| Target | num_leaves | min_data_in_leaf | Validation pinball |  |
|---|---:|---:|---:|---:|
| price | 63 | 100 | 4.102 | **chosen** |
| price | 63 | 500 | 4.116 |  |
| price | 15 | 500 | 4.119 |  |
| price | 15 | 100 | 4.124 |  |
| price minus trailing-week mean | 15 | 500 | 4.415 |  |
| price minus trailing-week mean | 15 | 100 | 4.434 |  |
| price minus trailing-week mean | 63 | 500 | 4.441 |  |
| price minus trailing-week mean | 63 | 100 | 4.500 |  |

- Predicting the price itself beat predicting its difference from the trailing week by about 0.3.
- Tree size and leaf size made little difference (all four price-level settings are within 0.03).
- Chosen trees per quantile, 0.05 to 0.95: 208, 256, 306, 417, 478, 158, 138, 86, 98, 145.
- The validation score is **optimistic**, because validation also chose the number of trees.

### SARIMAX (12 settings)

All include a constant and exogenous inputs, with no differencing. SARIMAX fits start on 2024-02-18,
when the weather data is complete.

| (p,d,q)×(P,D,Q,s) | Price transform | Error distribution | Validation pinball | Fits converged |  |
|---|---:|---:|---:|---:|---:|
| (1,0,1)×(1,0,1,7) | asinh | empirical | 4.779 | 98% | **chosen** |
| (1,0,1)×(1,0,1,7) | asinh | gaussian | 4.787 | 98% |  |
| (2,0,1)×(1,0,1,7) | asinh | empirical | 4.903 | 98% |  |
| (2,0,1)×(1,0,1,7) | asinh | gaussian | 4.907 | 98% |  |
| (1,0,0)×(1,0,0,7) | asinh | empirical | 4.940 | 100% |  |
| (1,0,0)×(1,0,0,7) | asinh | gaussian | 4.952 | 100% |  |
| (1,0,1)×(1,0,1,7) | linear | empirical | 5.021 | 98% |  |
| (2,0,1)×(1,0,1,7) | linear | empirical | 5.127 | 98% |  |
| (1,0,0)×(1,0,0,7) | linear | empirical | 5.189 | 100% |  |
| (1,0,1)×(1,0,1,7) | linear | gaussian | 5.316 | 98% |  |
| (2,0,1)×(1,0,1,7) | linear | gaussian | 5.347 | 98% |  |
| (1,0,0)×(1,0,0,7) | linear | gaussian | 5.489 | 100% |  |

- The asinh transform, which damps price spikes, beat the linear scale for every order.
- A first attempt on unscaled prices diverged in some half-hours. Prices are now rescaled, and fits with
  invalid variances are rejected.

### Chronos-2 (6 settings)

Only the history length and the use of covariates were tuned. The model weights were not fine-tuned.

| History (days) | Covariates | Validation pinball |  |
|---|---:|---:|---:|
| 170 | yes | 4.416 | **chosen** |
| 56 | yes | 4.590 |  |
| 14 | yes | 5.023 |  |
| 170 | no | 5.946 |  |
| 56 | no | 5.970 |  |
| 14 | no | 6.243 |  |

- Covariates matter most: they cut pinball loss by 1.2 to 1.5.
- Longer history helped each time. 170 days is close to the model's maximum input length.

## 3. Forecast accuracy

### Validation, July–December 2025

| Model | MAE £/MWh | Pinball £/MWh | CRPS £/MWh | Bias £/MWh | 80% band coverage | 90% band coverage |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 12.26 | 4.102 | 8.77 | -2.9 | 76.8% | 86.6% |
| Chronos-2 | 12.77 | 4.416 | 9.36 | +1.1 | 84.8% | 93.7% |
| SARIMAX | 13.82 | 4.779 | 10.16 | -4.2 | 76.5% | 86.4% |
| Seasonal naive | 24.20 | 8.947 | 18.84 | -0.4 | 81.4% | 90.5% |

### Test, January–October 2026

"Refit" rows use the chosen settings refitted on January 2024 to December 2025. They are a sensitivity
check, outside the original train/validation/test design.

| Model | MAE £/MWh | Pinball £/MWh | CRPS £/MWh | Bias £/MWh | 80% band coverage | 90% band coverage |
|---|---:|---:|---:|---:|---:|---:|
| Chronos-2 | 18.64 | 6.386 | 13.54 | +1.6 | 81.8% | 92.3% |
| SARIMAX refit | 23.64 | 8.326 | 17.66 | -3.2 | 66.9% | 79.4% |
| SARIMAX | 27.65 | 9.833 | 20.82 | +2.9 | 64.9% | 76.7% |
| LightGBM refit | 30.86 | 11.562 | 24.74 | -23.1 | 41.8% | 56.4% |
| LightGBM | 31.34 | 11.605 | 24.88 | -23.1 | 43.4% | 58.0% |
| Seasonal naive | 33.70 | 12.419 | 26.15 | -1.5 | 75.2% | 85.8% |

### Test MAE by month (£/MWh)

| Month | Mean price | Chronos-2 | SARIMAX refit | SARIMAX | LightGBM refit | LightGBM | Seasonal naive |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-01 | 97.1 | 12.8 | 17.2 | 20.7 | 16.7 | 18.0 | 21.2 |
| 2026-02 | 79.7 | 10.9 | 9.6 | 10.4 | 11.3 | 12.5 | 15.5 |
| 2026-03 | 95.5 | 21.7 | 21.4 | 21.9 | 22.8 | 22.9 | 44.4 |
| 2026-04 | 82.2 | 19.8 | 20.3 | 20.4 | 20.5 | 20.3 | 36.3 |
| 2026-05 | 104.9 | 13.8 | 17.0 | 16.4 | 19.4 | 20.3 | 18.7 |
| 2026-06 | 96.2 | 20.4 | 22.5 | 22.7 | 22.6 | 23.0 | 31.8 |
| 2026-07 | 106.2 | 15.3 | 20.5 | 21.9 | 25.9 | 26.9 | 27.6 |
| 2026-08 | 129.9 | 17.2 | 22.9 | 22.0 | 39.0 | 39.8 | 32.8 |
| 2026-09 | 129.6 | 27.6 | 39.5 | 45.1 | 61.5 | 61.2 | 52.8 |
| 2026-10 | 151.4 | 26.6 | 44.5 | 73.4 | 67.4 | 67.0 | 54.8 |

### Test pinball loss by month

| Month | Mean price | Chronos-2 | SARIMAX refit | SARIMAX | LightGBM refit | LightGBM | Seasonal naive |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-01 | 97.1 | 4.69 | 5.74 | 7.16 | 5.41 | 5.72 | 8.32 |
| 2026-02 | 79.7 | 3.72 | 3.29 | 3.60 | 3.81 | 4.07 | 5.57 |
| 2026-03 | 95.5 | 7.16 | 7.41 | 7.58 | 7.84 | 7.85 | 16.23 |
| 2026-04 | 82.2 | 6.77 | 7.29 | 7.42 | 6.95 | 6.82 | 13.24 |
| 2026-05 | 104.9 | 4.69 | 5.74 | 5.55 | 6.60 | 6.72 | 6.70 |
| 2026-06 | 96.2 | 7.38 | 8.08 | 8.19 | 8.09 | 8.09 | 12.12 |
| 2026-07 | 106.2 | 5.28 | 7.34 | 7.84 | 9.50 | 9.60 | 10.17 |
| 2026-08 | 129.9 | 5.88 | 7.72 | 7.52 | 15.50 | 15.58 | 11.67 |
| 2026-09 | 129.6 | 9.13 | 14.62 | 16.59 | 24.41 | 24.12 | 20.10 |
| 2026-10 | 151.4 | 9.04 | 15.71 | 26.34 | 26.89 | 26.86 | 19.67 |

### Test CRPS by month

| Month | Mean price | Chronos-2 | SARIMAX refit | SARIMAX | LightGBM refit | LightGBM | Seasonal naive |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-01 | 97.1 | 9.92 | 12.38 | 15.44 | 11.66 | 12.38 | 17.14 |
| 2026-02 | 79.7 | 7.89 | 7.03 | 7.66 | 8.12 | 8.74 | 11.67 |
| 2026-03 | 95.5 | 15.26 | 15.80 | 16.16 | 16.89 | 16.94 | 34.39 |
| 2026-04 | 82.2 | 14.34 | 15.34 | 15.58 | 14.80 | 14.51 | 28.13 |
| 2026-05 | 104.9 | 9.92 | 12.30 | 11.87 | 14.13 | 14.39 | 14.08 |
| 2026-06 | 96.2 | 15.47 | 17.05 | 17.28 | 17.36 | 17.38 | 25.41 |
| 2026-07 | 106.2 | 11.18 | 15.48 | 16.59 | 20.46 | 20.72 | 21.29 |
| 2026-08 | 129.9 | 12.46 | 16.45 | 15.97 | 33.13 | 33.38 | 24.76 |
| 2026-09 | 129.6 | 19.45 | 30.56 | 34.73 | 51.95 | 51.45 | 42.04 |
| 2026-10 | 151.4 | 19.28 | 33.48 | 55.73 | 57.58 | 57.60 | 41.75 |

### Validation MAE by month (£/MWh)

| Month | Mean price | Chronos-2 | SARIMAX | LightGBM | Seasonal naive |
|---|---:|---:|---:|---:|---:|
| 2025-07 | 79.5 | 10.0 | 10.7 | 9.2 | 17.3 |
| 2025-08 | 71.4 | 13.4 | 13.9 | 12.1 | 25.5 |
| 2025-09 | 65.4 | 18.1 | 17.8 | 15.7 | 36.2 |
| 2025-10 | 72.6 | 13.6 | 14.4 | 13.1 | 30.1 |
| 2025-11 | 75.9 | 11.9 | 14.4 | 13.7 | 21.1 |
| 2025-12 | 74.8 | 9.7 | 11.9 | 10.0 | 15.2 |

### Test pinball loss by quantile

| Model | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chronos-2 | 2.90 | 4.64 | 6.97 | 8.41 | 9.17 | 9.32 | 8.93 | 6.49 | 4.27 | 2.74 |
| SARIMAX refit | 4.37 | 6.33 | 8.94 | 10.56 | 11.49 | 11.82 | 11.51 | 8.75 | 5.81 | 3.67 |
| SARIMAX | 5.41 | 7.75 | 10.76 | 12.57 | 13.55 | 13.83 | 13.37 | 10.09 | 6.72 | 4.27 |
| LightGBM refit | 3.01 | 5.02 | 8.42 | 11.31 | 13.85 | 15.43 | 16.55 | 16.60 | 14.72 | 10.70 |
| LightGBM | 2.95 | 5.02 | 8.55 | 11.53 | 13.93 | 15.67 | 16.76 | 16.73 | 14.27 | 10.65 |
| Seasonal naive | 6.24 | 9.66 | 13.27 | 15.30 | 16.44 | 16.85 | 16.59 | 13.61 | 9.89 | 6.34 |

### Validation pinball loss by quantile

| Model | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chronos-2 | 2.14 | 3.27 | 4.76 | 5.71 | 6.24 | 6.38 | 6.16 | 4.57 | 3.00 | 1.93 |
| SARIMAX | 2.17 | 3.47 | 5.12 | 6.16 | 6.72 | 6.91 | 6.70 | 5.06 | 3.36 | 2.11 |
| LightGBM | 1.64 | 2.69 | 4.19 | 5.25 | 5.88 | 6.13 | 6.05 | 4.47 | 2.87 | 1.85 |
| Seasonal naive | 4.22 | 7.09 | 9.85 | 11.21 | 11.89 | 12.10 | 11.88 | 9.83 | 7.10 | 4.31 |

### Test calibration

Share of actual prices at or below each forecast quantile. A well-calibrated model matches the column header.

| Model | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chronos-2 | 4% | 10% | 20% | 31% | 40% | 49% | 59% | 81% | 91% | 97% |
| SARIMAX refit | 8% | 11% | 17% | 22% | 29% | 36% | 44% | 64% | 78% | 88% |
| SARIMAX | 10% | 14% | 19% | 25% | 31% | 39% | 47% | 66% | 79% | 87% |
| LightGBM refit | 3% | 6% | 10% | 13% | 15% | 20% | 24% | 38% | 48% | 59% |
| LightGBM | 2% | 6% | 10% | 13% | 17% | 20% | 25% | 38% | 49% | 60% |
| Seasonal naive | 7% | 12% | 23% | 32% | 41% | 49% | 57% | 76% | 87% | 93% |

## 4. Why the rankings changed between validation and test

**LightGBM did not follow the price rise.** Its highest median forecast in test was £139/MWh, and its
October 2026 bias was −£61/MWh. Trees predict from levels seen in fitting, which fits this pattern.
Refitting on 2024–2025 barely helped, since those years have similar price levels. This is an
explanation consistent with the results; it has not been isolated by a separate experiment.

**SARIMAX overshot in some half-hours.** Actual prices peaked at £561 and exceeded £300 in 14
half-hours.

| Model | Highest median forecast | Half-hours with median above £300 |
|---|---:|---:|
| Chronos-2 | £277 | 0 |
| SARIMAX refit | £798 | 125 |
| SARIMAX | £1,408 | 281 |
| LightGBM refit | £142 | 0 |
| LightGBM | £139 | 0 |
| Seasonal naive | £561 | 14 |

The seasonal naive model repeats last week's prices, so its extremes are real past prices. For SARIMAX, the
likely cause is that reversing the asinh transform magnifies large forecasts when inputs move outside their
fitted range.

**Chronos-2 stayed close to calibrated** in test, with little bias. It reads the most recent 170 days
directly, so it can follow a change in price level without refitting.

### Inputs LightGBM relied on (median model)

| Input | Share of split gain |
|---|---:|
| `price_week_mean` | 18.4% |
| `fc_residual_demand_mw` | 13.9% |
| `known_gas_sap_gbp_per_mwh_th` | 8.5% |
| `price_lag2d` | 5.8% |
| `fc_demand_nd_da_mw` | 3.8% |
| `fc_wind100m_ms` | 2.5% |
| `price_lag7d` | 2.1% |
| `fc_embedded_solar_mw` | 2.0% |
| `price_d1_morning` | 1.8% |
| `fc_embedded_wind_mw` | 1.7% |

## 5. Battery dispatch (test period)

**Setup:** 50 MW / 100 MWh, 95% efficiency each way, at most
1 cycle a day, each day starts and ends 50% full. A mixed-integer program
schedules each day on the **median** forecast; revenue is settled at the actual price. "Perfect
foresight" schedules on the actual price and is the upper bound. No fees, degradation cost, imbalance
exposure or price impact are included. These battery settings are assumptions, not a specific asset.

| Forecast used to schedule | Revenue | Share of perfect foresight | £k per MW (10 months) | Losing days | Cycles per day |
|---|---:|---:|---:|---:|---:|
| Perfect foresight | £1,880,142 | 100.0% | 37.6 | 0 | 1.000 |
| Chronos-2 | £1,409,669 | 75.0% | 28.2 | 13 | 1.000 |
| SARIMAX refit | £1,399,530 | 74.4% | 28.0 | 14 | 1.000 |
| LightGBM refit | £1,353,621 | 72.0% | 27.1 | 13 | 0.997 |
| LightGBM | £1,348,649 | 71.7% | 27.0 | 11 | 0.997 |
| SARIMAX | £1,334,965 | 71.0% | 26.7 | 13 | 0.999 |
| Seasonal naive | £900,452 | 47.9% | 18.0 | 41 | 1.000 |

### Daily revenue

| Forecast used | Mean day | Median day | Std dev | Worst day | Best day |
|---|---:|---:|---:|---:|---:|
| Perfect foresight | £6,185 | £4,623 | £4,499 | £816 | £36,576 |
| Chronos-2 | £4,637 | £3,263 | £4,096 | −£3,386 | £22,993 |
| SARIMAX refit | £4,604 | £3,286 | £4,013 | −£2,441 | £23,455 |
| LightGBM refit | £4,453 | £3,130 | £3,953 | −£1,321 | £20,267 |
| LightGBM | £4,436 | £3,093 | £3,978 | −£865 | £22,625 |
| SARIMAX | £4,391 | £3,177 | £4,009 | −£4,323 | £29,828 |
| Seasonal naive | £2,962 | £2,096 | £3,643 | −£6,058 | £19,336 |

### Revenue by month (£ thousand)

| Month | Perfect foresight | Chronos-2 | SARIMAX refit | LightGBM refit | LightGBM | SARIMAX | Seasonal naive |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-01 | 119.5 | 76.2 | 80.6 | 73.8 | 76.7 | 72.5 | 47.2 |
| 2026-02 | 83.8 | 61.4 | 57.5 | 61.2 | 58.0 | 48.4 | 45.9 |
| 2026-03 | 185.4 | 141.8 | 144.7 | 140.7 | 138.8 | 138.1 | 74.1 |
| 2026-04 | 203.6 | 134.5 | 140.8 | 143.8 | 145.4 | 131.7 | 78.3 |
| 2026-05 | 119.8 | 83.9 | 85.6 | 87.7 | 88.1 | 84.3 | 55.5 |
| 2026-06 | 212.0 | 159.7 | 159.7 | 143.1 | 147.2 | 168.7 | 106.1 |
| 2026-07 | 195.5 | 152.6 | 158.4 | 144.9 | 143.8 | 149.2 | 93.8 |
| 2026-08 | 193.3 | 145.7 | 139.6 | 139.5 | 128.5 | 134.8 | 99.2 |
| 2026-09 | 298.0 | 232.8 | 221.8 | 219.2 | 215.8 | 211.4 | 145.4 |
| 2026-10 | 269.3 | 221.1 | 210.8 | 199.7 | 206.4 | 195.9 | 155.1 |

### Reading the revenue results
- **The top two are not separable.** Chronos-2 earned £10,139 more than SARIMAX refit. A bootstrap
  over the 304 days gives a 95% range of −£38,136 to £55,655, which includes zero. (The bootstrap treats
  days as independent.)
- **Price error and revenue rank differently.** LightGBM has a much larger MAE than Chronos-2 but earns
  within a few points of it, because dispatch depends mainly on ordering cheap and expensive half-hours.
- **Every model beats the naive schedule** by a wide margin.
- The daily cycle limit binds almost every day, so a different limit would change these figures.

## 6. Limitations
- Realised series are today's revised values, not what was visible on the day.
- Small data gaps: 24 half-hours have no traded price (not scored or traded); the demand forecast is
  missing for 288 half-hours and the embedded forecasts for 432; 16 faulty generation periods were blanked.
  A few interconnector readings exceed the link's usual range and were left in.
- Weather is from the GFS model, two-day-old run; 100 m wind starts on 2024-02-17.
- NESO demand forecast publish times are read as UK clock time, despite being labelled UTC in the file.
- NESO embedded forecast times are read as UTC.
- One fit is used for the whole of each period. In live use, models would be refitted regularly.
- One test period with an unusual price rise; rankings may differ in calmer conditions.
- Chronos-2 was released before the test period, as far as is known, but its pretraining data has not
  been checked. Some overlap with the validation period cannot be ruled out.

## 7. Suggested next steps
1. Refit all models monthly through validation and test, and repeat the tuning on validation under that rule.
2. Agree a selection rule that is robust to level shifts, for example validation over several separate windows.
3. Test LightGBM's price-difference target and a cap on SARIMAX extremes **on validation data**, and judge
   them on new data after October 2026, since the test results have now been seen.
4. Try dispatching on the mean of the forecast distribution, and add a degradation cost.

## Reproducing

```bash
uv sync
uv run python -m power_price_forecast_agent.history
uv run python -m power_price_forecast_agent.dataset
uv run python -m power_price_forecast_agent.experiment
```

The underlying files are in `data/results/` (not tracked by git). This document is a snapshot and does not
update when the experiment is re-run.
