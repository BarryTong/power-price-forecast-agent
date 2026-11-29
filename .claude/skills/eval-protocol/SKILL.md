---
name: eval-protocol
description: Rules for evaluating models in this project. Use before training, tuning, selecting or scoring any model, before touching data dated after the development period, and before changing EVAL_PLAN.md or docs/results.md.
---

# Evaluation protocol

`EVAL_PLAN.md` is the pre-registration. Read it before any evaluation work.

## Never
- Modify `EVAL_PLAN.md` once test results have been seen. This includes "small fixes" and wording.
  Before that, change it only if the user asks, as its own commit with the reason in its revision log.
- Set `EVAL_UNLOCK_TEST`, pass `unlock_test=True`, or download data dated after the development
  period. Only the user starts the final evaluation. If a task seems to need test data, stop and ask.
- Read anything under `data/locked/` directly, or edit `docs/test_access_log.jsonl`.
- Write or edit `docs/results.md` by hand. It is written only by
  `uv run python -m power_price_forecast_agent.report`.
- Weaken a gate check or its threshold, skip or delete a test, or edit `docs/gate_report.json`
  to get a pass.
- Change the primary model, its settings, the metric or the test window because of test results.

## Always
- Load data through `testlock.load_table()`.
- Choose models and settings on development data only, by the rule in the plan.
- Before writing results: `uv run python -m power_price_forecast_agent.gate`, then `... .report`.
- If a gate check fails, report which and why. Do not write results. Fix the cause only if it is a
  bug, and say what changed.
- Label results for anything other than the primary model as exploratory, and say when a
  difference's 95 % interval includes zero.
