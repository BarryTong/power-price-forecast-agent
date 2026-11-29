"""Forecast every scheme, choose settings, score and value the battery.

Usage:  uv run python -m power_price_forecast_agent.experiment [stage ...]
Stages: naive lightgbm sarimax chronos evaluate battery   (default: all)

Each model stage forecasts every window of the three schemes (``windows.py``),
for both targets and every setting, and stores all of it. ``evaluate`` then
chooses settings by mean pinball loss on each scheme's own development series
and reports that choice on 2026.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import models as m
from . import testlock
from . import windows as w
from .battery import Battery, dispatch, revenue
from .features import TARGET, TARGETS
from .history import ROOT
from .metrics import MEDIAN, QCOLS, crps, pinball, score

RESULTS = ROOT / "data" / "results"
STAGES = {"naive": "seasonal_naive", "lightgbm": "lightgbm",
          "sarimax": "sarimax", "chronos": "chronos"}
UNFITTED = {"seasonal_naive", "chronos"}  # one forecast per day serves every scheme
KEYS = ["model", "target", "scheme"]
BOOTSTRAP_DRAWS = 10_000
BLOCK_DAYS = 7


def load() -> pd.DataFrame:
    """Development rows only (see testlock.py)."""
    return testlock.load_table()


def unfitted_window() -> m.Window:
    """One window from the first day any scheme scores to the last."""
    return m.Window("all", "2024-01-01", w.cv_folds()[0].start, w.TEST[1])


# -------------------------------------------------------------------- forecast
def run_model(model: str) -> None:
    df = load()
    windows = [unfitted_window()] if model in UNFITTED else w.all_windows()
    (RESULTS / "forecasts").mkdir(parents=True, exist_ok=True)
    for target in TARGETS:
        t0 = time.time()
        diagnostics: list = []
        extra = {"diagnostics": diagnostics} if model == "sarimax" else {}
        out = m.forecast(df, model, target, windows, **extra)
        spans = {x.name: np.flatnonzero(m.in_days(df, x.start, x.end)) for x in windows}
        frames = []
        for (window, config), q in out.items():
            f = pd.DataFrame(q.astype(np.float32), columns=QCOLS)
            f.insert(0, "row", spans[window])
            f.insert(0, "config", config)
            f.insert(0, "window", window)
            frames.append(f)
        pd.concat(frames, ignore_index=True).to_parquet(
            RESULTS / "forecasts" / f"{model}__{target}.parquet", index=False)
        if diagnostics:
            pd.DataFrame(diagnostics).to_csv(
                RESULTS / f"sarimax_fits__{target}.csv", index=False)
        print(f"[{model}] {target}: {len(out)} window x setting forecasts, "
              f"{time.time() - t0:.0f}s", flush=True)


# -------------------------------------------------------------------- evaluate
def series_matrix(df: pd.DataFrame, raw: pd.DataFrame, model: str) -> dict:
    """{series: (table rows, {config: quantiles})} from one model's stored windows."""
    out = {}
    for name, (windows, first, last) in w.series().items():
        rows = np.flatnonzero(m.in_days(df, first, last))
        wanted = ["all"] if model in UNFITTED else windows
        part = raw[raw["window"].isin(wanted) & raw["row"].isin(rows)]
        by_config = {}
        for config, g in part.groupby("config", sort=False):
            g = g.sort_values("row")
            if not np.array_equal(g["row"].to_numpy(), rows):
                raise ValueError(f"{model} {name} {config}: rows missing or repeated")
            by_config[config] = g[QCOLS].to_numpy(dtype=float)
        out[name] = (rows, by_config)
    return out


def block_bootstrap(daily: np.ndarray, statistic=np.mean) -> tuple[float, float]:
    """95 % interval for ``statistic`` of a daily series, resampling whole weeks."""
    rng = np.random.default_rng(0)
    n = len(daily)
    starts = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, int(np.ceil(n / BLOCK_DAYS))))
    idx = ((starts[:, :, None] + np.arange(BLOCK_DAYS)) % n).reshape(BOOTSTRAP_DRAWS, -1)[:, :n]
    stats = statistic(daily[idx], axis=1)
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def evaluate() -> None:
    df = load()
    price = df[TARGET].to_numpy()
    store: dict = {}
    for model in STAGES.values():
        for target in TARGETS:
            raw = pd.read_parquet(RESULTS / "forecasts" / f"{model}__{target}.parquet")
            store[model, target] = series_matrix(df, raw, model)

    # Score every model on the same periods: those with a price and every forecast.
    common = {}
    for name, (windows, first, last) in w.series().items():
        rows = store["seasonal_naive", "price"][name][0]
        ok = np.isfinite(price[rows])
        for s in store.values():
            for q in s[name][1].values():
                ok &= np.isfinite(q).all(axis=1)
        common[name] = ok
        print(f"[evaluate] {name}: {ok.sum()} of {len(rows)} periods scored")

    def values(model, target, name, config):
        rows, by_config = store[model, target][name]
        ok = common[name]
        return rows[ok], price[rows][ok], by_config[config][ok]

    tuning = []
    for (model, target), s in store.items():
        for name, (_, by_config) in s.items():
            for config in by_config:
                _, y, q = values(model, target, name, config)
                tuning.append({"model": model, "target": target, "series": name, "config": config,
                               "mae": np.abs(y - q[:, MEDIAN]).mean(), "pinball": pinball(y, q).mean()})
    tuning = pd.DataFrame(tuning)
    tuning.to_csv(RESULTS / "tuning_all.csv", index=False)

    chosen = {}
    for scheme, (choose_on, _) in w.SCHEMES.items():
        for (model, target), g in tuning[tuning["series"] == choose_on].groupby(["model", "target"]):
            chosen[model, target, scheme] = g.loc[g["pinball"].idxmin(), "config"]

    metrics, per_window, monthly, per_quantile, transfer, daily = [], [], [], [], [], {}
    pred_dir = RESULTS / "predictions"
    pred_dir.mkdir(exist_ok=True)
    day_of = df["settlement_date"]
    windows_by_day = {"cv": w.cv_folds(), "rolling_valid": w.rolling(), "rolling_test": w.rolling()}
    for (model, target, scheme), config in chosen.items():
        key = {"model": model, "target": target, "scheme": scheme}
        for part, name in zip(["valid", "test"], w.SCHEMES[scheme]):
            rows, y, q = values(model, target, name, config)
            metrics.append({**key, "part": part, "series": name, "config": config,
                            **score(y, q), "bias": float((q[:, MEDIAN] - y).mean()),
                            "max_median": float(q[:, MEDIAN].max())})
            per_quantile.append({**key, "part": part,
                                 **dict(zip(QCOLS, pinball(y, q).mean(axis=0))),
                                 **{f"below_{c}": float((y <= q[:, k]).mean())
                                    for k, c in enumerate(QCOLS)}})
            for x in windows_by_day.get(name, []):
                inside = day_of.iloc[rows].between(x.start, x.end).to_numpy()
                if inside.any():
                    per_window.append({**key, "part": part, "window": x.name, "fit_end": x.fit_end,
                                       "start": x.start, "end": x.end,
                                       **score(y[inside], q[inside])})
            if part == "test":
                month = day_of.iloc[rows].dt.strftime("%Y-%m").to_numpy()
                for value in np.unique(month):
                    inside = month == value
                    monthly.append({**key, "month": value, **score(y[inside], q[inside])})
                out = df.iloc[rows][["start_utc", "settlement_date", "settlement_period", TARGET]]
                out = out.reset_index(drop=True).join(pd.DataFrame(q, columns=QCOLS))
                out.to_parquet(pred_dir / f"{model}__{target}__{scheme}.parquet", index=False)
                loss = pd.DataFrame({"day": day_of.iloc[rows].to_numpy(),
                                     "pinball": pinball(y, q).mean(axis=1),
                                     "crps": crps(y, q)})
                daily[model, target, scheme] = loss.groupby("day").mean()
        # The same setting under each way of fitting, on 2026.
        for name in ["holdout_test", "static_test", "rolling_test"]:
            _, y, q = values(model, target, name, config)
            transfer.append({**key, "config": config, "fit": name, **score(y, q)})

    pd.DataFrame(metrics).to_csv(RESULTS / "metrics.csv", index=False)
    pd.DataFrame(per_window).to_csv(RESULTS / "metrics_by_window.csv", index=False)
    pd.DataFrame(monthly).to_csv(RESULTS / "metrics_by_month.csv", index=False)
    pd.DataFrame(per_quantile).to_csv(RESULTS / "quantiles.csv", index=False)
    pd.DataFrame(transfer).to_csv(RESULTS / "fit_comparison.csv", index=False)
    pd.concat([d.assign(model=k[0], target=k[1], scheme=k[2]) for k, d in daily.items()]) \
        .to_csv(RESULTS / "daily_loss.csv")

    # Paired comparison: spread target minus price target, daily mean pinball.
    paired = []
    for model in STAGES.values():
        for scheme in w.SCHEMES:
            diff = (daily[model, "spread", scheme]["pinball"]
                    - daily[model, "price", scheme]["pinball"]).to_numpy()
            low, high = block_bootstrap(diff)
            paired.append({"model": model, "scheme": scheme, "spread_minus_price": diff.mean(),
                           "low_95": low, "high_95": high})
    pd.DataFrame(paired).to_csv(RESULTS / "spread_vs_price.csv", index=False)

    test = pd.DataFrame(metrics).query("part == 'test'").sort_values("pinball")
    print(test[KEYS + ["mae", "pinball", "crps", "coverage_80", "bias"]]
          .round(3).to_string(index=False))


# --------------------------------------------------------------------- battery
def _battery_day(job):
    day, actual, forecasts = job
    tradable = np.isfinite(actual)
    out = []
    for name, price in {"perfect_foresight": actual, **forecasts}.items():
        c, d = dispatch(price, tradable=tradable)
        out.append({"strategy": name, "settlement_date": day,
                    "revenue_gbp": revenue(c, d, actual), "discharged_mwh": float(d.sum() * 0.5)})
    return out


def run_battery() -> None:
    df = load()
    rows = np.flatnonzero(m.in_days(df, *w.TEST))
    medians = {}
    for path in sorted((RESULTS / "predictions").glob("*__*__*.parquet")):
        p = pd.read_parquet(path)
        full = pd.Series(np.nan, index=pd.DatetimeIndex(df["start_utc"].iloc[rows]))
        full.loc[pd.DatetimeIndex(p["start_utc"])] = p[QCOLS[MEDIAN]].to_numpy()
        # A period not scored (no price) is not traded; its forecast value is moot.
        medians[path.stem] = full.fillna(0.0).to_numpy()
    actual = df[TARGET].to_numpy()[rows]
    day = df["settlement_date"].iloc[rows].reset_index(drop=True)
    jobs = [(d, actual[idx], {n: v[idx] for n, v in medians.items()})
            for d, idx in day.groupby(day).indices.items()]
    with ProcessPoolExecutor(8) as pool:
        daily = pd.DataFrame([r for out in pool.map(_battery_day, jobs) for r in out])
    daily.to_csv(RESULTS / "battery_daily.csv", index=False)

    total = daily.groupby("strategy")[["revenue_gbp", "discharged_mwh"]].sum()
    total["capture_of_perfect"] = total["revenue_gbp"] / total.loc["perfect_foresight", "revenue_gbp"]
    total["cycles_per_day"] = total["discharged_mwh"] / 0.95 / Battery().energy_mwh / len(jobs)
    by_day = daily.pivot(index="settlement_date", columns="strategy", values="revenue_gbp")
    total["mean_day_gbp"] = by_day.mean()
    total["median_day_gbp"] = by_day.median()
    total["worst_day_gbp"] = by_day.min()
    total["losing_days"] = (by_day < 0).sum()
    total = total.sort_values("revenue_gbp", ascending=False)
    total.to_csv(RESULTS / "battery_summary.csv")
    best = total.drop("perfect_foresight").index[0]
    gaps = []
    for name in total.index:
        if name not in ("perfect_foresight", best):
            diff = (by_day[best] - by_day[name]).to_numpy()
            low, high = block_bootstrap(diff, np.sum)
            gaps.append({"best": best, "other": name, "gap_gbp": diff.sum(),
                         "low_95": low, "high_95": high})
    pd.DataFrame(gaps).to_csv(RESULTS / "battery_gaps.csv", index=False)
    (RESULTS / "battery_spec.json").write_text(json.dumps(asdict(Battery()), indent=1))
    print(total.round(3).to_string())


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    stages = sys.argv[1:] or [*STAGES, "evaluate", "battery"]
    if len(stages) > 1:
        # One process per stage, so LightGBM and torch never share one.
        for s in stages:
            subprocess.run([sys.executable, "-u", "-m", __spec__.name, s], check=True)
        return
    stage = stages[0]
    t0 = time.time()
    if stage in STAGES:
        run_model(STAGES[stage])
    else:
        {"evaluate": evaluate, "battery": run_battery}[stage]()
    print(f"-- {stage} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
