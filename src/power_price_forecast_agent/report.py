"""Write docs/results.md from the saved results. The only writer of that file.

Usage:  uv run python -m power_price_forecast_agent.report

Refuses to run unless the eval gate passed and nothing has changed since.
"""

if __name__ != "__main__":
    raise ImportError("run as: uv run python -m power_price_forecast_agent.report")

import hashlib
import json

import numpy as np
import pandas as pd

from . import experiment as e
from . import gate, prereg
from . import models as m
from . import windows as w
from .features import EXOG, GAS, SPARK_FACTOR

gate_report = gate.require_pass()  # before anything is read or written
gate_t = "\n".join(["| Check | Result | Detail |", "|---|---|---|"] +
                   [f"| {c['check']} | {'pass' if c['passed'] else 'FAIL'} | {c['detail']} |"
                    for c in gate_report["checks"]])

R = e.RESULTS
read = lambda n: pd.read_csv(R / f"{n}.csv")
NAMES = {"chronos": "Chronos-2", "lightgbm": "LightGBM", "sarimax": "SARIMAX",
         "seasonal_naive": "Seasonal naive", "perfect_foresight": "Perfect foresight"}
MODELS = ["chronos", "lightgbm", "sarimax", "seasonal_naive"]
TARGETS = ["price", "spread"]
SCHEMES = ["holdout", "cv", "rolling"]

def table(head, rows, left=1):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * left + "---:|" * (len(head) - left)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)

def gbp(v):
    return ("−" if v < 0 else "") + f"£{abs(v):,.0f}"

def signed(v, d=2):
    return f"{v:+.{d}f}".replace("-", "−")

df = e.load()
day = df.settlement_date
metrics = read("metrics")
M = metrics.set_index(["model", "target", "scheme", "part"])
bw, bm = read("metrics_by_window"), read("metrics_by_month")
tuning = read("tuning_all")
batt = read("battery_summary").set_index("strategy")
bdaily, gaps = read("battery_daily"), read("battery_gaps")
spec = json.loads((R / "battery_spec.json").read_text())
sv = read("spread_vs_price").set_index(["model", "scheme"])
fit = read("fit_comparison").set_index(["model", "target", "scheme", "fit"])
quant = read("quantiles")
dl = read("daily_loss")
preds = {(mo, t, s): pd.read_parquet(R / "predictions" / f"{mo}__{t}__{s}.parquet")
         for mo in MODELS for t in TARGETS for s in SCHEMES}

# ------------------------------------------------------------ data
rows = []
for name, a, b in [("2024", "2024-01-01", "2024-12-31"), ("2025", "2025-01-01", "2025-12-31"),
                   ("2026 Jan-Oct (test)", *w.TEST)]:
    s = df[day.between(a, b)]
    y = s.mid_price_gbp_per_mwh
    sp = y - SPARK_FACTOR * s[GAS]
    rows.append([name, f"{y.count():,}", f"{y.mean():.1f}", f"{y.std():.1f}", f"{y.max():.0f}",
                 int((y < 0).sum()), f"{s[GAS].mean():.1f}", f"{sp.mean():.1f}", f"{sp.std():.1f}"])
data_t = table(["Period", "Priced half-hours", "Mean price", "Price std dev", "Max price", "Negative",
                "Mean gas £/MWh_th", "Mean spread", "Spread std dev"], rows)

# ------------------------------------------------------------ settings
def setting(model, config):
    c = dict(kv.split("=") for kv in config.split(";"))
    if model == "chronos":
        return f"{c['context_days']} days of history"
    if model == "seasonal_naive":
        return f"{c['window_days']}-day error window, " + ("4-hour blocks" if c["block_hours"] == "4" else "all hours pooled")
    if model == "lightgbm":
        mode = "level" if c["target_mode"] == "level" else "minus week mean"
        return f"{mode}, {c['num_leaves']} leaves, min {c['min_data_in_leaf']}, {c['rounds']} trees"
    short = lambda s: s
    tr = "asinh" if c["transform"] == "asinh" else "linear"
    return f"{c['order']}, {tr}, {c['residuals']} errors"

chosen_t = table(["Model", "Target", "holdout", "cv", "rolling"],
    [[NAMES[mo], t] + [setting(mo, M.loc[(mo, t, s, "valid"), "config"]) for s in SCHEMES]
     for mo in MODELS for t in TARGETS], left=5)

def score_rows(part, scheme_list):
    out = []
    for s in scheme_list:
        sel = metrics[(metrics.part == part) & (metrics.scheme == s)].sort_values("pinball")
        for r in sel.itertuples():
            out.append([NAMES[r.model], r.target, f"{r.mae:.2f}", f"{r.pinball:.3f}", f"{r.crps:.2f}",
                        signed(r.bias, 1), f"{r.coverage_80:.0%}", f"{r.coverage_90:.0%}"])
    return table(["Model", "Target", "MAE", "Pinball", "CRPS", "Bias", "80% cover", "90% cover"], out, left=2)

valid_t = {s: score_rows("valid", [s]) for s in SCHEMES}

# ------------------------------------------------------------ test overview
def test_row(mo, t, s):
    return M.loc[(mo, t, s, "test")]

grid_t = table(["Model", "Target", "holdout (frozen to Jun 2025)", "cv (one fit to Dec 2025)", "rolling (monthly refit)"],
    [[NAMES[mo], t] + [f"{test_row(mo, t, s).pinball:.3f} / {test_row(mo, t, s).mae:.2f} / {test_row(mo, t, s).crps:.2f}"
                       for s in SCHEMES] for mo in MODELS for t in TARGETS], left=2)

def detail(s):
    return score_rows("test", [s])

# what each scheme's own criterion would have picked
picks = []
for s in SCHEMES:
    v = metrics[(metrics.part == "valid") & (metrics.scheme == s)]
    v = v.loc[v.pinball.idxmin()]
    t_all = metrics[(metrics.part == "test") & (metrics.scheme == s)].sort_values("pinball").reset_index(drop=True)
    rank = t_all.index[(t_all.model == v.model) & (t_all.target == v.target)][0] + 1
    picks.append([s, f"{NAMES[v.model]}, {v.target}", f"{v.pinball:.3f}",
                  f"{test_row(v.model, v.target, s).pinball:.3f}", f"{rank} of {len(t_all)}"])
picks_t = table(["Scheme", "Secondary: lowest validation pinball", "Validation", "2026 test", "Rank on test"],
                picks, left=2)

# the registered primary, as the gate computed it from EVAL_PLAN.md section 3
sel = gate_report["selection"]
plan_sel = prereg.plan()["selection"]
primary_t = table(["Role", "Model", "Target", "Setting", f"Pinball {plan_sel['start']} to {plan_sel['end']}"],
    [[role, NAMES[sel[key]["model"]], sel[key]["target"], setting(sel[key]["model"], sel[key]["config"]),
      f"{score:.4f}" if score is not None else ""]
     for role, key, score in [("**Primary**", "primary", sel["primary_pinball"]),
                              ("Runner-up", "runner_up", sel["runner_up_pinball"]),
                              ("Benchmark", "benchmark", None)]], left=4)

fit_t = table(["Model", "Target", "Frozen to Jun 2025", "One fit to Dec 2025", "Monthly refit"],
    [[NAMES[mo], t] + [f"{fit.loc[(mo, t, 'rolling', f)].pinball:.3f}"
                       for f in ["holdout_test", "static_test", "rolling_test"]]
     for mo in MODELS for t in TARGETS], left=2)

# paired gaps against Chronos-2 price (rolling scheme)
def daily(mo, t, s):
    x = dl[(dl.model == mo) & (dl.target == t) & (dl.scheme == s)]
    return x.set_index("day").pinball

base = daily("chronos", "price", "rolling")
rows = []
for mo, t in [("chronos", "spread"), ("lightgbm", "spread"), ("sarimax", "spread"),
              ("lightgbm", "price"), ("sarimax", "price"), ("seasonal_naive", "price")]:
    d = (daily(mo, t, "rolling") - base).to_numpy()
    lo, hi = e.block_bootstrap(d)
    rows.append([f"{NAMES[mo]}, {t}", signed(d.mean(), 3), f"{signed(lo, 3)} to {signed(hi, 3)}",
                 "yes" if lo > 0 or hi < 0 else "no"])
vs_chronos_t = table(["Against Chronos-2 price", "Pinball difference", "95% interval", "Clear?"], rows)

sv_t = table(["Model", "Scheme", "Spread minus price pinball", "95% interval", "Clear?"],
    [[NAMES[mo], s, signed(sv.loc[(mo, s)].spread_minus_price, 3),
      f"{signed(sv.loc[(mo, s)].low_95, 3)} to {signed(sv.loc[(mo, s)].high_95, 3)}",
      "yes" if sv.loc[(mo, s)].low_95 > 0 or sv.loc[(mo, s)].high_95 < 0 else "no"]
     for mo in MODELS for s in SCHEMES], left=2)

# ------------------------------------------------------------ CV folds
folds = w.cv_folds()
def fold_table(t):
    rows = []
    sel = bw[(bw.scheme == "cv") & (bw.part == "valid") & (bw.target == t)]
    piv = sel.pivot(index="window", columns="model", values="pinball")
    for f in folds:
        y = df[day.between(f.start, f.end)].mid_price_gbp_per_mwh
        rows.append([f.name[2:], f"{f.start} to {f.end}", f"{m.pd.Timestamp(f.fit_end).date()}",
                     f"{y.mean():.1f}"] + [f"{piv.loc[f.name, mo]:.2f}" for mo in MODELS])
    rows.append(["**mean**", "", "", ""] + [f"**{piv[mo].mean():.2f}**" for mo in MODELS])
    rows.append(["std dev", "", "", ""] + [f"{piv[mo].std():.2f}" for mo in MODELS])
    return table(["Fold", "Validation days", "Fit ends", "Mean price"] + [NAMES[x] for x in MODELS], rows, left=3)

def fold_mae(t):
    sel = bw[(bw.scheme == "cv") & (bw.part == "valid") & (bw.target == t)]
    return sel

# SARIMAX blow-up: per-fold pinball of the asinh and linear variants of the simpler order
from . import metrics as mx
def sarimax_folds(t):
    raw = pd.read_parquet(R / f"forecasts/sarimax__{t}.parquet")
    y = df.mid_price_gbp_per_mwh.to_numpy()
    out = {}
    for (win, cfg), g in raw[raw.window.str.startswith("cv")].groupby(["window", "config"]):
        i, q = g.row.to_numpy(), g[mx.QCOLS].to_numpy(float)
        ok = np.isfinite(y[i]) & np.isfinite(q).all(1)
        out[win, cfg] = mx.pinball(y[i][ok], q[ok]).mean()
    return pd.Series(out).unstack()

def big(v):
    return f"{v:.2f}" if v < 1000 else f"{v:.1e}"

blow = []
for t in TARGETS:
    p = sarimax_folds(t)
    a = "order=(1,0,0)x(1,0,0,7);transform=asinh;residuals=empirical"
    n = "order=(1,0,0)x(1,0,0,7);transform=none;residuals=empirical"
    blow.append([t, big(p.loc["cv01", a]), big(p.loc["cv01", n]), big(p.loc["cv02", a]), big(p.loc["cv02", n]),
                 f"{p[a].iloc[2:].mean():.2f}", f"{p[n].iloc[2:].mean():.2f}"])
blow_t = table(["Target", "Fold 1 asinh", "Fold 1 linear", "Fold 2 asinh", "Fold 2 linear",
                "Folds 3-10 asinh", "Folds 3-10 linear"], blow)

# ------------------------------------------------------------ rolling months
def month_table(t, part):
    if part == "valid":
        sel = bw[(bw.scheme == "rolling") & (bw.part == "valid") & (bw.target == t)].copy()
        sel["month"] = sel.start.str[:7]
    else:
        sel = bm[(bm.scheme == "rolling") & (bm.target == t)]
    piv = sel.pivot(index="month", columns="model", values="pinball")
    mae = sel.pivot(index="month", columns="model", values="mae")
    rows = []
    for month, r in piv.iterrows():
        y = df[day.dt.strftime("%Y-%m") == month].mid_price_gbp_per_mwh
        fit_end = (pd.Timestamp(month + "-01") - pd.Timedelta(days=2)).date()
        rows.append([month, str(fit_end), f"{y.mean():.1f}"]
                    + [f"{r[mo]:.2f} / {mae.loc[month, mo]:.1f}" for mo in MODELS])
    rows.append(["**mean of months**", "", ""]
                + [f"**{piv[mo].mean():.2f} / {mae[mo].mean():.1f}**" for mo in MODELS])
    return table(["Month", "Fit ends", "Mean price"] + [NAMES[x] for x in MODELS], rows, left=2)

def holdout_month_table():
    rows = []
    for month in sorted(bm.month.unique()):
        r = [month]
        for mo, t in [("lightgbm", "price"), ("lightgbm", "spread"), ("sarimax", "price"), ("sarimax", "spread"), ("chronos", "price")]:
            v = bm[(bm.scheme == "holdout") & (bm.month == month) & (bm.model == mo) & (bm.target == t)]
            r.append(f"{v.pinball.iloc[0]:.2f}")
        rows.append(r)
    return table(["Month", "LightGBM price", "LightGBM spread", "SARIMAX price", "SARIMAX spread", "Chronos-2 price"], rows)

# ------------------------------------------------------------ calibration and extremes
levels = mx.QCOLS
def calib_table(s):
    rows = []
    for mo in MODELS:
        for t in TARGETS:
            r = quant[(quant.model == mo) & (quant.target == t) & (quant.scheme == s) & (quant.part == "test")].iloc[0]
            rows.append([NAMES[mo], t] + [f"{r['below_' + c]:.0%}" for c in levels])
    return table(["Model", "Target"] + [f"{int(c[1:]) / 100:g}" for c in levels], rows, left=2)

actual = preds[("chronos", "price", "rolling")]
actual_max = actual.mid_price_gbp_per_mwh.max()
ext = []
for mo in MODELS:
    for t in TARGETS:
        cells = []
        for s in SCHEMES:
            cells.append(f"£{preds[(mo, t, s)].q50.max():,.0f}")
        ext.append([NAMES[mo], t] + cells)
ext_t = table(["Model", "Target"] + SCHEMES, ext, left=2)
sx = preds[("sarimax", "price", "holdout")]
n_big = int((sx.q50 > 600).sum()); d_big = sx[sx.q50 > 600].settlement_date.nunique()

# ------------------------------------------------------------ battery
def label(name):
    if name == "perfect_foresight":
        return ["Perfect foresight", "", ""]
    mo, t, s = name.split("__")
    return [NAMES[mo], t, s]

def collapse(order):
    """Strategies with identical revenue (same forecasts under several schemes) share a row."""
    groups = {}
    for n in order:
        lab = label(n)
        key = (lab[0], lab[1], round(batt.loc[n].revenue_gbp, 2))
        groups.setdefault(key, []).append(n)
    return list(groups.values())

wide = bdaily.pivot(index="settlement_date", columns="strategy", values="revenue_gbp")
groups = collapse(batt.index)
def schemes_of(g):
    s = [label(n)[2] for n in g]
    return "all" if len(s) == 3 else ", ".join(x for x in SCHEMES if x in s)

rows = []
for g in groups:
    n = g[0]; r = batt.loc[n]; lab = label(n)
    rows.append([lab[0], lab[1], schemes_of(g) if lab[1] else "", gbp(r.revenue_gbp), f"{r.capture_of_perfect:.1%}",
                 f"{r.revenue_gbp / spec['power_mw'] / 1000:.1f}", gbp(r.mean_day_gbp), gbp(r.median_day_gbp),
                 gbp(r.worst_day_gbp), int(r.losing_days), f"{r.cycles_per_day:.3f}"])
batt_t = table(["Forecast used", "Target", "Scheme", "Revenue", "Share of perfect", "£k per MW",
                "Mean day", "Median day", "Worst day", "Losing days", "Cycles/day"], rows, left=3)

best = gaps.best.iloc[0]
rows, seen = [], set()
for r in gaps.itertuples():
    lab = label(r.other)
    key = (lab[0], lab[1], round(r.gap_gbp, 2))
    if key in seen:
        continue
    seen.add(key)
    g = next(g for g in groups if r.other in g)
    rows.append([lab[0], lab[1], schemes_of(g), gbp(r.gap_gbp), f"{gbp(r.low_95)} to {gbp(r.high_95)}",
                 "yes" if r.low_95 > 0 else "no"])
gap_t = table(["Compared with the best", "Target", "Scheme", "Revenue gap", "95% interval", "Clear?"], rows, left=3)

show = ["perfect_foresight", "sarimax__spread__rolling", "chronos__price__rolling",
        "lightgbm__spread__rolling", "seasonal_naive__price__rolling"]
mrev = wide.groupby(wide.index.astype(str).str[:7]).sum()
mrev_t = table(["Month", "Perfect", "SARIMAX spread rolling", "Chronos-2 price", "LightGBM spread rolling", "Seasonal naive"],
    [[i] + [f"{r[c] / 1000:,.1f}" for c in show] for i, r in mrev.iterrows()])

# ------------------------------------------------------------ appendix: every setting
def all_settings(model):
    out = []
    for t in TARGETS:
        x = tuning[(tuning.model == model) & (tuning.target == t)].pivot(index="config", columns="series", values="pinball")
        x = x.sort_values("rolling_valid")
        rows = [[setting(model, c)] + [big(x.loc[c, s]) for s in ["holdout_valid", "cv", "rolling_valid"]] for c in x.index]
        out.append(f"**Target: {t}**\n\n" + table(["Setting", "holdout", "cv", "rolling"], rows))
    return "\n\n".join(out)

conv = {t: read(f"sarimax_fits__{t}") for t in TARGETS}
conv_txt = ", ".join(f"{(~c.converged).sum()} of {len(c):,} for {t}" for t, c in conv.items())
fallbacks = sum(int(c.fallback.sum()) for c in conv.values())

def tr(mo, t, s, col="pinball"):
    return test_row(mo, t, s)[col]

bb = batt.loc["sarimax__spread__rolling"]
cg = gaps[gaps.other == "chronos__spread__rolling"].iloc[0]
scored = {n: (int((day.between(a, b) & df.mid_price_gbp_per_mwh.notna()).sum())) for n, (_, a, b) in w.series().items()}

doc = f"""# Day-ahead GB power price forecasting: cross-validation, rolling training and spread target

Experiment run of 2026-11-29. Target: GB half-hourly Market Index Price (Elexon MID, APXMIDP), delivery days
2024-01-01 to 2026-10-31. All prices and errors are in £/MWh. Pinball loss, MAE and CRPS are
lower-is-better. The earlier one-split experiment is in [results_v1.md](results_v1.md).

**Status under [EVAL_PLAN.md](../EVAL_PLAN.md):** every number here is from the development period. What this
report calls the 2026 test is development data under the plan and is exploratory. The pre-registered test
window is {prereg.plan()['test']['start']} to {prereg.plan()['test']['end']}. It is prospective: no result
can exist before April 2027, and **nothing here is an out-of-sample result**.

**Primary scheme: rolling.** The holdout and cv schemes are exploratory. Rolling was made primary after all
three had been seen, so only the prospective test can check that choice.

Eval gate run {gate_report['run']}:

{gate_t}

## Registered primary

Chosen by the rule of EVAL_PLAN.md section 3 (`selection.py`), checked against the plan by the gate: the
lowest mean pinball over every model, target and setting, on the monthly rolling forecasts of
{plan_sel['start']} to {plan_sel['end']}. These months are development data, so this choice is exploratory
until the holdout.

{primary_t}

The runner-up is {sel['gap']:.4f} behind ({sel['gap_pct']:.2f}%): the choice is within noise. The plan adds
no tie-break and does not switch for an insignificant gap.

## Summary (secondary analysis)

Everything below compares the settings each scheme chose for itself (each model, target and scheme
separately, on 2025 validation days). These per-scheme picks are a secondary analysis; they do not choose
the primary.

| Question | Answer |
|---|---|
| Lowest 2026 error | **Chronos-2**: pinball {tr('chronos','price','rolling'):.3f}, MAE {tr('chronos','price','rolling','mae'):.2f}, CRPS {tr('chronos','price','rolling','crps'):.2f} |
| Best model fitted on our data, 2026 | **LightGBM on the spread, refitted monthly**: pinball {tr('lightgbm','spread','rolling'):.3f}, MAE {tr('lightgbm','spread','rolling','mae'):.2f}. Its gap to Chronos-2 is not clear of noise |
| Does monthly refitting help? | Yes for LightGBM and SARIMAX, with the setting held fixed. LightGBM on price goes from {tr('lightgbm','price','cv'):.2f} (one fit to 2025) to {tr('lightgbm','price','rolling'):.2f} |
| Does the spread target help? | For LightGBM yes, and for SARIMAX in its asinh form. No change for Chronos-2, linear SARIMAX or the naive rule |
| Highest 2026 battery revenue | **SARIMAX spread, rolling**: {gbp(bb.revenue_gbp)} ({bb.capture_of_perfect:.1%} of perfect foresight). Its lead of {gbp(cg.gap_gbp)} over Chronos-2 is not clear of noise |

**2025 validation did not reliably pick the 2026 winner.** Taking the lowest validation pinball under
each scheme:

{picks_t}

Only the cross-validation scheme's pick held up. One year of test data cannot show that
cross-validation is the better selection rule in general.

**2026 is no longer an untouched test period.** The design of this run (shared inputs, spread target,
grid ranges) was decided after the first version's 2026 results had been seen. Settings are still
chosen from 2025-or-earlier scores only, but treat the 2026 figures as somewhat optimistic until
confirmed on data after October 2026.

## 1. Checks made before this run

### Same inputs, no future information
- LightGBM, SARIMAX and Chronos-2 get the same inputs: target history, the {len(EXOG)} forecast, lagged-gas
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
{data_t}

Spread = price − {SPARK_FACTOR:g} × lagged gas price (`known_gas_sap_gbp_per_mwh_th`). 2026 is much dearer than
the calibration years, which matters for any model that cannot extrapolate.

### Information boundary
Day D is forecast at **D-1 10:00 UK**. The target history runs to D-2, plus D-1 periods ending by 08:00.
Forecast inputs are the latest version published by then; the gas price is the newest value published by then.
Where the day-ahead demand forecast is not out by then, it is filled from the demand and embedded-generation
outturns of D-7 and the embedded forecasts for D.

### Targets, models and scores
- **price** is forecast directly. **spread** forecasts are converted back to price by adding the same
  known gas term, so both are scored in £/MWh of power. The gas price stays an input in both cases.
  The factor is a heat rate of {SPARK_FACTOR:g} MWh_th/MWh_e (50 % efficiency) and excludes carbon costs.
- **Seasonal naive:** same half-hour on D-7, quantiles from its recent errors. **LightGBM:** one tree model
  per quantile. **SARIMAX:** one daily regression with seasonal ARIMA errors for each half-hour.
  **Chronos-2:** pretrained `amazon/chronos-2`; only the history length is chosen, weights are not trained.
- Quantiles 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95.
- **MAE** of the median; **pinball** averaged over the 10 quantiles; **CRPS** from the quantile function
  (linear between quantiles, flat beyond 0.05 and 0.95, so tails are understated); **bias** = median
  forecast minus actual; **cover** = share of actuals inside the 0.1–0.9 and 0.05–0.95 bands.
- All models are scored on the same half-hours: every one with a price ({scored['cv']:,} in cross-validation,
  {scored['rolling_valid']:,} in rolling validation, {scored['rolling_test']:,} in the 2026 test).

## 3. Evaluation schemes and how settings were chosen

| Scheme | Settings chosen on | 2026 forecast with |
|---|---|---|
| holdout | Jul–Dec 2025, fitted on Jan 2024–Jun 2025 | the same frozen fit |
| cv | 10 folds over 2024–2025, each 66 days, fitted on everything before | one fit on 2024–2025 |
| rolling | the 12 months of 2025, fitted on everything before each month | refit every month |

**Criterion (secondary analysis):** the lowest mean pinball loss on the scheme's own validation days,
chosen separately for each model, target and scheme. Pinball was used because it scores the whole forecast
distribution. The registered primary is chosen differently, by EVAL_PLAN.md section 3 (see the top).

Validation numbers of different schemes cover different days, so compare them only within a scheme.
Each chosen setting's validation score is the best of its grid, so it flatters that model, more so for
LightGBM (32 settings per target) than for Chronos-2 (3).

### Chosen settings
{chosen_t}

- Several choices sit at the edge of their grid: Chronos-2 history (longest tried), the naive error window
  (longest tried), LightGBM minimum leaf size of 500 (largest tried) and 100 trees in the holdout price
  setting (fewest tried). Wider grids might do slightly better.
- SARIMAX fits that did not converge: {conv_txt}. Fits falling back to a simpler model: {fallbacks}.
- Chronos-2 and the naive rule have nothing to fit, so their forecasts for a given setting are identical
  under all three schemes.

Every setting tried is listed in the appendix.

## 4. Cross-validation, 2024–2025

The folds are time-ordered: no fold is fitted on later data. The first block of days (to 2024-03-11) is
only ever used for fitting.

### Validation scores of the chosen settings
{valid_t['cv']}

### Pinball by fold, price target
{fold_table('price')}

### Pinball by fold, spread target
{fold_table('spread')}

### Why SARIMAX chose the linear form here
The asinh price transform blew up on the two shortest fits, which dominates a mean over folds:

{blow_t}

On folds 3–10 asinh was slightly better. Choosing the linear form is still the safer call, given that asinh
also produced extreme forecasts in 2026 (section 8). With the linear form, the price and spread targets give
almost the same forecasts, because the gas price is already a regressor.

## 5. Rolling training

Each month is forecast from a fit on all data up to two days before it starts, so each calibration has one
more month than the last. Settings are those chosen on the 2025 months. Cells show **pinball / MAE**.

### Validation months, 2025: price target
{month_table('price', 'valid')}

### Validation months, 2025: spread target
{month_table('spread', 'valid')}

### Validation scores over all of 2025
{valid_t['rolling']}

### Rolled forward, January to October 2026: price target
{month_table('price', 'test')}

### Rolled forward, January to October 2026: spread target
{month_table('spread', 'test')}

## 6. 2026 test results, January to October

### All schemes side by side
Cells show **pinball / MAE / CRPS**.

{grid_t}

The setting differs between columns, so a column can beat another for that reason too: SARIMAX on price does
better under cv (linear form) than under rolling (asinh form).

### Detail: rolling (monthly refit)
{detail('rolling')}

### Detail: cv (one fit on 2024–2025)
{detail('cv')}

### Detail: holdout (frozen fit to June 2025)
{detail('holdout')}

### Effect of refitting, with the setting held fixed
2026 pinball for the setting chosen by the rolling scheme:

{fit_t}

### Holdout-scheme pinball by month
{holdout_month_table()}

### Are the differences larger than noise?
Rolling scheme, daily mean pinball minus that of Chronos-2 on price. Intervals come from resampling whole
weeks; positive means worse than Chronos-2.

{vs_chronos_t}

## 7. Price target against spread target

2026 pinball with the spread target minus with the price target. Negative means the spread target is better.
Each side uses its own chosen setting.

{sv_t}

- **LightGBM** gains the most. Trees cannot predict beyond the price levels they were fitted on, and 2026
  prices are far higher. Subtracting the gas term moves much of that rise out of what the model must
  predict. The gain shrinks to {signed(sv.loc[('lightgbm','rolling')].spread_minus_price)} with monthly refits, which also keep up with the level.
- **SARIMAX** gains where the chosen form is asinh (holdout, rolling). In the linear form the two targets are
  the same model written two ways.
- **Chronos-2** already receives the gas price as an input and shows no difference.
- **Seasonal naive** shows no difference: gas moves little within a week.
- The factor {SPARK_FACTOR:g} was given, not estimated, and no other factor was tried.

## 8. Calibration and extreme forecasts, 2026

### Share of actuals at or below each forecast quantile, rolling scheme
A well calibrated forecast has each share equal to the column heading.

{calib_table('rolling')}

Chronos-2 is close to calibrated. LightGBM and SARIMAX forecasts mostly sit too low in 2026, and their bands are too narrow.

### Highest median forecast
The highest actual price was £{actual_max:,.0f}.

{ext_t}

- The frozen SARIMAX asinh price model forecast medians above £600 for {n_big} half-hours on {d_big} days,
  up to £{sx.q50.max():,.0f}. Its back-transform magnifies errors exponentially at high levels. This is why
  its holdout price error is so large.
- LightGBM fitted without 2026 data on price never forecasts far above £{max(preds[('lightgbm','price','holdout')].q50.max(), preds[('lightgbm','price','cv')].q50.max()):,.0f}.

## 9. Battery dispatch, January to October 2026

{spec['power_mw']:g} MW / {spec['energy_mwh']:g} MWh battery, {spec['charge_eff']:.0%} efficiency each way, at most {spec['max_cycles_per_day']:g} cycle a day,
each day starting and ending half full. A mixed-integer programme schedules each day on the **median**
forecast; revenue is settled at the actual price. No fees or degradation cost, and the battery is assumed
not to move the price.

### Revenue
{batt_t}

### Is the best strategy clearly ahead?
Revenue of {' '.join(label(best))} minus each other strategy over the period, with intervals from
resampling whole weeks:

{gap_t}

Selecting the best of {len(batt) - 1} strategies on the test period itself overstates its lead.

### Monthly revenue, £ thousand
{mrev_t}

## 10. Comparison with the first version

Holdout scheme, price target, 2026 test pinball:

| Model | First version | This run |
|---|---:|---:|
| Chronos-2 | 6.386 | {tr('chronos','price','holdout'):.3f} |
| SARIMAX, frozen | 9.833 | {tr('sarimax','price','holdout'):.3f} |
| LightGBM, frozen | 11.605 | {tr('lightgbm','price','holdout'):.3f} |
| Seasonal naive | 12.419 | {tr('seasonal_naive','price','holdout'):.3f} |

The runs are not like for like: inputs, the NESO stamp correction, fit end dates, LightGBM tree selection,
Chronos-2 input filling and SARIMAX scaling all changed together, so differences cannot be attributed to
any one of them.

## 11. Limitations
- The 2026 caveat in the summary.
- The price history, and the D-7 outturns in the demand fallback, are values as downloaded, not as first
  published. The effect has not been measured.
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
{all_settings('seasonal_naive')}

### LightGBM
"level" predicts the target directly; "minus week mean" predicts its departure from the trailing-week mean.

{all_settings('lightgbm')}

### SARIMAX
{all_settings('sarimax')}

### Chronos-2
{all_settings('chronos')}

## Files
Result tables are in `data/results/` (not tracked by git): `metrics.csv`, `metrics_by_window.csv`,
`metrics_by_month.csv`, `tuning_all.csv`, `fit_comparison.csv`, `quantiles.csv`, `daily_loss.csv`,
`spread_vs_price.csv`, `battery_*.csv` and `predictions/` (2026 quantile forecasts per model, target and scheme).
Reproduce with `uv run python -m power_price_forecast_agent.experiment`, which runs the stages one after
another. Do not run Chronos-2 at the same time as the other models on a 16 GB machine: it runs out of memory.
"""
out = prereg.ROOT / "docs" / "results.md"
out.write_text(doc)
(prereg.ROOT / "docs" / "results.gate.json").write_text(json.dumps(
    {"sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "gate_run": gate_report["run"],
     "fingerprint": gate_report["fingerprint"]}, indent=1) + "\n")
print(len(doc.splitlines()), "lines")
