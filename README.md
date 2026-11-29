# Power Price Forecast Agent

Goal: forecast GB half-hourly power prices (Elexon MID, APXMIDP) day-ahead. Then value a
battery dispatched by a MILP against those forecasts, compared with the perfect-foresight value.

## Status: day-ahead forecasts and battery valuation, 2024-01 to 2026-10

```bash
uv sync
uv run pytest
uv run python -m power_price_forecast_agent.history      # download (cached per source)
uv run python -m power_price_forecast_agent.dataset      # grouped half-hourly table
uv run python -m power_price_forecast_agent.experiment   # forecast, choose, score, battery MILP (hours)
uv run python -m power_price_forecast_agent.gate         # eval gate, writes docs/gate_report.json
uv run python -m power_price_forecast_agent.report       # writes docs/results.md, only if the gate passed
```

## Read this before quoting any number

- **There is no out-of-sample result yet.** Every number in this repository so far comes from the
  development period (2024-01 to 2026-10), including the 2026-01 to 2026-10 figures labelled "test".
  They were seen while the models and the experiment were being designed.
- **The holdout is prospective.** The pre-registered test window, 2026-12-01 to 2027-03-31, lies in
  the future. Results cannot be produced until April 2027.
- **Primary scheme: rolling** (refit every month). `holdout` and `cv` are exploratory comparisons and
  cannot be used to pick the model. Rolling was chosen after the results of all three had been seen on
  development data, so only the prospective test can check that choice.

[EVAL_PLAN.md](EVAL_PLAN.md) is the pre-registration: selection rule, metrics, test window and the eval
gate. `testlock.load_table` refuses data after the development period unless a person unlocks it, and
logs every request. Downloads drop rows dated after 2026-10-31; anything later belongs in `data/locked/`.
This prevents accidents and leaves a trace. It does not stop code that reads files or calls the public
APIs directly.

[docs/results.md](docs/results.md) holds results, tuning record and battery revenue. It currently
predates the demand-forecast fallback (see Inputs below) and is rewritten only after the gate passes.
The first version of the experiment is kept in [docs/results_v1.md](docs/results_v1.md).

### Evaluation schemes

Primary scheme: **rolling**. The other two are exploratory. In this table the 2026 months are development
data.

| Scheme | Settings chosen on | 2026-01 to 2026-10 forecast with |
|---|---|---|
| holdout | Jul-Dec 2025, fitted on Jan 2024-Jun 2025 | the same frozen fit |
| cv | 10 time-ordered folds over 2024-2025 (66 days each, expanding fit) | one fit on 2024-2025 |
| rolling | monthly forecasts of 2025, one more month of fit each step | monthly refits |

Settings are chosen by lowest mean pinball loss, separately for each model, target and scheme.
Windows are defined in `windows.py`.

### Information boundary and inputs
- Day D is forecast at D-1 10:00 UK. The target history runs to D-2, plus D-1 periods ending by 08:00.
- Every fit stops at D-2 of the first day it forecasts.
- LightGBM, SARIMAX and Chronos-2 get the same inputs: target history, the 11 forecast, lagged-gas and
  holiday columns (`features.EXOG`), a weekend flag and the half-hour of the day. Seasonal naive is a
  benchmark that uses the target history only.
- No model gets outturn demand, generation, flows or NIV as an input of its own. **One exception inside a
  forecast column:** when NESO's day-ahead demand forecast is not out by the cut-off,
  `fc_demand_nd_da_mw` is filled with National Demand outturn of D-7 plus that day's embedded wind and
  solar estimates, minus the embedded forecasts for D (`dataset.demand_fallback`).
- `tests/test_no_lookahead.py` checks this for every model and target: changing anything not knowable
  at the decision time, or any column outside the shared set, leaves the forecast bit-for-bit the same.

### Targets
- `price`: the MID price.
- `spread`: price - 2.0 x `known_gas_sap_gbp_per_mwh_th`. Forecasts are converted back by adding the
  same known gas term, so both targets are scored in GBP/MWh of power.
- The 2.0 is a heat rate in MWh_th of gas per MWh_e of power, i.e. a 50 % efficient plant. It excludes
  carbon costs, so this is not a clean spark spread.

### Models and scores
- Seasonal naive (same half-hour D-7, quantiles from recent errors); LightGBM (one model per quantile);
  SARIMAX (one daily model per local half-hour); Chronos-2 (`amazon/chronos-2`, pretrained; only the
  context length is chosen, the weights are not fine-tuned).
- Quantiles: 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95.
- MAE of the median, mean pinball loss, CRPS (quantile function linear between quantiles, flat beyond
  0.05 and 0.95), 80 % and 90 % interval coverage.
- Battery: 50 MW / 100 MWh, 95 % efficiency each way, at most 1 cycle a day, starts and ends each day
  half full. Scheduled on the median forecast, settled at the realised MID price; no fees or
  degradation cost, and the battery is assumed not to move the price.

## NESO timestamp check

**Question:** are NESO's publication stamps really UTC?

**Answer:** only since June 2026. Before that they are UK clock time.

| Feed | Stamp column | UK local time | UTC |
|---|---|---|---|
| Embedded wind & solar forecast archive | `Forecast_Datetime` (no zone) | up to 2026-06-12 11:12 | from 2026-06-12 11:54 |
| Day-ahead demand forecast | `Publish_Datetime` (has a `Z` suffix in both periods) | up to 2026-06-24 | from 2026-06-25 |

Evidence:
- **Embedded:** each forecast starts at a half-hour that NESO labels in GMT. Before the switch the gap
  between the stamp and that half-hour jumps by exactly 60 minutes in summer if the stamp is read as
  UTC, and is constant if read as UK time. After the switch it is the other way round.
- **Embedded:** the forecasts are hourly, yet none is stamped 01:xx on a spring clock-change night (that
  hour does not exist in the UK). In autumn, two hours of forecast horizon pass between 01:12 and 02:12.
- **Demand:** NESO's field description says `Publish_Datetime` is "GMT/BST" and "follows clock changes".
  From 2026-06-25 the summer publish time reads an hour earlier (08:33 not 09:33) and returns to 09:33
  on the day the clocks go back. The switch date for this feed is the weaker of the two findings: it is
  inferred from publish times alone. It does not change which forecast is selected.

`neso_time.py` converts each stamp by its period. Correcting the embedded feed changed 13,635 wind and
13,337 solar half-hours (summers up to 2026-06-12; mean change 30 MW wind, 96 MW solar). The old
reading was an hour conservative in those summers, so it used older forecasts and did not leak.
The demand-forecast values did not change.

Not covered: the stamps record when a forecast was *produced*. NESO does not say when each one appeared
on the portal.

### Saved output

`uv run pytest tests/test_neso_time.py -v` (evidence rows are saved in `tests/fixtures/`):

```
tests/test_neso_time.py::test_embedded_before_switch_is_not_utc PASSED
tests/test_neso_time.py::test_embedded_before_switch_is_uk_local PASSED
tests/test_neso_time.py::test_embedded_after_switch_is_utc PASSED
tests/test_neso_time.py::test_embedded_skips_the_hour_that_does_not_exist_locally PASSED
tests/test_neso_time.py::test_embedded_autumn_night_has_two_hours_between_0112_and_0212[2024-10-27] PASSED
tests/test_neso_time.py::test_embedded_autumn_night_has_two_hours_between_0112_and_0212[2025-10-26] PASSED
tests/test_neso_time.py::test_converted_embedded_stamps_have_one_offset_per_feed PASSED
tests/test_neso_time.py::test_demand_publish_time_moves_with_utc_after_switch PASSED
tests/test_neso_time.py::test_conversion[2025-01-15T09:12:00-2025-01-15 09:12] PASSED
tests/test_neso_time.py::test_conversion[2025-07-15T09:12:00-2025-07-15 08:12] PASSED
tests/test_neso_time.py::test_conversion[2025-07-15T09:12:00Z-2025-07-15 08:12] PASSED
tests/test_neso_time.py::test_conversion[2025-03-30T00:59:00-2025-03-30 00:59] PASSED
tests/test_neso_time.py::test_conversion[2025-03-30T02:00:00-2025-03-30 01:00] PASSED
tests/test_neso_time.py::test_conversion[2025-10-26T01:30:00-2025-10-26 01:30] PASSED
tests/test_neso_time.py::test_conversion[2026-07-15T09:12:00-2026-07-15 09:12] PASSED
tests/test_neso_time.py::test_conversion[2026-11-15T09:12:00-2026-11-15 09:12] PASSED
16 passed in 0.83s
```

`uv run python -m power_price_forecast_agent.neso_time`:

```
Embedded forecast: minutes from stamp to first target half-hour (median)
                     lag_if_utc_min  lag_if_local_min  lag_converted_min
feed          bst                                                       
after switch  False           -30.0             -30.0              -30.0
              True            -37.0             -97.0              -37.0
before switch False           -18.0             -18.0              -18.0
              True             42.0             -18.0              -18.0

Clock-change nights: stamps issued 00:00-04:00 and rows in each forecast
  2024-03-31: 00:12 (622), 00:42 (621), 02:12 (620), 03:12 (618)
  2024-10-27: 00:12 (626), 01:12 (624), 02:12 (620), 03:12 (618)
  2025-03-30: 00:12 (622), 02:12 (620), 03:12 (618)
  2025-10-26: 00:12 (626), 01:12 (624), 02:12 (620), 03:12 (618)
  2026-03-29: 00:12 (622), 02:12 (620), 03:12 (618)
  2026-10-25: 00:51 (622), 01:53 (620), 02:53 (618), 03:53 (616)

Demand forecast: most common publish clock time by month
delivery_date
2025-11    09:33
2025-12    09:33
2026-01    09:33
2026-02    09:33
2026-03    09:33
2026-04    09:33
2026-05    09:33
2026-06    09:33
2026-07    08:33
2026-08    08:33
2026-09    08:33
2026-10    08:33
2026-11    09:33
```

## Data notes
- Weather is Open-Meteo GFS `previous_day2`; 100 m wind starts 2024-02-17.
- Revisions: the price history (target lags), and the D-7 demand and embedded-generation outturns behind
  the demand fallback, are the values as downloaded, not as first published. The size of this effect has
  not been measured.
- Outputs: `data/processed/model_2024-01_2026-10.*` and `data/results/`.

## Earlier step: one-week exploration

```bash
uv sync
uv run pytest
uv run python -m power_price_forecast_agent.build_week 2026-10-01   # start date of a 7-day window
```

A window running past 2026-10-31 is now refused (test-data lock). The week of 2026-11-01 built in that
step has been moved to `data/locked/after_cutoff/`.

Outputs:
- `data/raw/*.parquet`: one file per source, as pulled.
- `data/processed/week_<start>.{parquet,csv,xlsx}`: the joined half-hourly table.
- `data/processed/week_<start>_data_dictionary.csv`: role, source and description of every column
  (the same as the xlsx `data_dictionary` sheet).
  The xlsx header colours mark each column's role: blue = target, green = realised, amber = **forecast**,
  purple = realised but published before the decision time (`known_`), peach = calendar.
  Forecast columns are also prefixed `fc_`.

## Conventions
- Every timestamp is tz-aware **UTC** (`start_utc` = settlement-period start). `start_uk_local` is for labels only.
- UTC is derived from (settlement date, SP), which handles 46/50-period days. It is checked against Elexon's `startTime`.
- Decision time for delivery day D is D-1 10:00 Europe/London (`timeutils.DECISION_LOCAL_TIME`).
  Forecast vintages are the latest issued at or before that time. Weather uses Open-Meteo `previous_day2`, so every hour of D comes from a run that was public before the cut-off.
- Gas day runs 05:00-05:00 UK. `gas_sap_*` is not available at decision time; use `known_gas_sap_*`.
- FUELHH sign: interconnector + = import into GB; pumped storage - = pumping.
- Units are in column names: `_gbp_per_mwh_th` (thermal), `_mw`, `_mwh`, `_gbp_per_mwh`, `_c`, `_ms`, `_wm2`.

## Sources

Column names below are those of the one-week build; the long table groups them.
| Source | Dataset | Columns | Type | Used by current models |
|---|---|---|---|---|
| Elexon Insights | MID (APXMIDP) | `mid_price_gbp_per_mwh`, `mid_volume_mwh` | realised (target) | price: target and its lags; volume only blanks untraded periods |
| Elexon Insights | DISEBSP | `ssp/sbp_gbp_per_mwh`, `niv_mwh` | realised | downloaded, not used by current models |
| Elexon Insights | FUELHH | `gen_<fuel>_mw` | realised | downloaded, not used by current models |
| Elexon Insights | WINDFOR | `fc_wind_bm_mw` | **forecast** | yes |
| Elexon Insights | OCNMFD, OCNMFD2 | `fc_surplus_daily_mw`, `fc_margin_daily_mw` | **forecast** (daily) | yes |
| National Gas | SAP, Actual Day (`PUBOB603`) | `gas_sap_*`, `known_gas_sap_*` | realised / lagged | yes, as `known_gas_sap_*` only |
| gov.uk | Bank holidays JSON | `is_holiday_england_wales`, `is_holiday_scotland` | calendar | yes |
| NESO | Historic Demand Data 2026 | `demand_nd_mw`, `demand_tsd_mw`, `embedded_*_est_mw` | realised | only in the demand fallback (D-7 demand and embedded estimates); `demand_tsd_mw` not used |
| NESO | Day Ahead Half Hourly Demand Forecast | `fc_demand_nd_da_mw` | **forecast** | yes |
| NESO | Embedded Wind & Solar Forecast Archive 2026 | `fc_embedded_wind/solar_mw` | **forecast** | yes |
| Open-Meteo | Previous Runs API (`previous_day2`) | `fc_temp_c_*`, `fc_wind100m_ms_*`, `fc_ghi_wm2_*` | **forecast** | yes (5-point means) |
