---
name: power-forecast
description: How to use the power-forecast MCP tools (forecast_price, explain_inputs, optimise_battery) to answer questions about GB day-ahead power price forecasts and battery value for a historical delivery date. Use whenever quoting a forecast, a forecast input or a battery revenue from this project.
---

# Using the power-forecast MCP tools

The server replays the backtest as of the decision time: for delivery date D, everything is what was
knowable at D-1 10:00 UK. It serves development dates only (2024 to 2026-10-31).

## Before quoting any number
1. **Check `gate_passed`.** If it is `false` (it is today), say so: the evaluation gate in EVAL_PLAN.md
   has not passed, so the number is not a validated result.
2. **Say it is development data.** `data_period` is `development`: these days were seen while the models
   were built and tuned, so the result is not out-of-sample evidence. If `day_used_to_choose_setting`
   is `true`, also say that the setting was picked using that very day.
3. **Give a band, not just the median.** Quote q50 with an interval, e.g. "median £82/MWh, 80 % band
   £71–96 (q10–q90)". For a day, summarise the peak and the off-peak rather than listing 48 rows.
4. **Name the model.** State model, target, scheme and `config`. Say whether `is_registered_primary`
   is true. It compares the response with the primary the eval gate computed from EVAL_PLAN.md's
   selection rule (`registered_primary`). Other settings are a secondary analysis.

## Which tool
- **"What was the forecast for D?"** Call `forecast_price`. Prices are GBP/MWh of power for both
  targets (the spread target already has 2.0 × known gas added back). Times are UTC; a day has 46, 48 or
  50 settlement periods.
- **"Where did that number come from?" / "what did the model know?"** Call `explain_inputs`. Report the
  source and publish time of the relevant input, and the gas day behind the known gas price. Also report
  where the price history stops (`last_history_period`, D-1 08:00 UK). Weather and holiday inputs have no
  publication stamp; say so rather than guessing one.
- **"What would a battery have earned?"** Call `optimise_battery`.
  - `prices="forecast"` gives the schedule a trader could have made at the decision time;
    `realized_revenue_gbp` is what it earned at actual MID prices.
  - `prices="actual"` is perfect foresight, an upper bound, not achievable.
  - Compare the two as "capture" (forecast revenue / perfect-foresight revenue).
  - State the battery spec you used.
  - With a list of prices, send exactly one value per settlement period for that day.

## Errors
Tool errors are written for you to act on. Change the request; do not work around it.
- **Locked holdout or buffer date:** do not try to reach that data another way. Tell the user that the
  test window is locked until the final evaluation.
- **"no stored 'rolling' forecast":** pick a date inside that scheme's range, or another scheme.
- **"'prices' has N values":** resend with the stated number of settlement periods.
