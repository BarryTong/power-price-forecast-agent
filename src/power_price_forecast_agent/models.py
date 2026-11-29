"""The four forecasters behind one entry point, :func:`forecast`.

A *window* is ``Window(name, fit_end, start, end)``: parameters are fitted on
delivery days ``FIT_START..fit_end`` and days ``start..end`` are forecast with
them. Every model sees only :func:`features.model_view` of the table.

Each runner returns ``{(window name, config id): quantiles}``, quantiles being
(rows of the window's days in table order) x (quantile levels).
"""

from __future__ import annotations

import itertools
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from .features import (SHARED, TARGET, build_features, daily_by_slot, local_slot, model_view,
                       shared_inputs)
from .metrics import QUANTILES
from .timeutils import LONDON

FIT_START = "2024-01-01"
WORKERS = 8


class Window(NamedTuple):
    name: str
    fit_end: str  # last delivery day whose data may be used to fit
    start: str    # first forecast day
    end: str      # last forecast day


def check(window: Window) -> None:
    """Day D is forecast at D-1 10:00, when D-1 is not complete: fit to D-2."""
    gap = (pd.Timestamp(window.start) - pd.Timestamp(window.fit_end)).days
    if gap < 2:
        raise ValueError(f"{window.name}: fit_end {window.fit_end} is too close to {window.start}")


def in_days(df: pd.DataFrame, start: str, end: str) -> np.ndarray:
    return pd.to_datetime(df["settlement_date"]).between(start, end).to_numpy()


def config_id(**settings) -> str:
    return ";".join(f"{k}={v}" for k, v in settings.items())


def _product(grid: dict) -> list[dict]:
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def _single_threaded() -> None:
    """Worker processes: one thread each, the pool provides the parallelism."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"


def _pool_map(fn, jobs: list) -> list:
    _single_threaded()
    with ProcessPoolExecutor(min(WORKERS, len(jobs))) as pool:
        return list(pool.map(fn, jobs))


# ------------------------------------------------------------- seasonal naive
NAIVE_GRID = {"window_days": [28, 56, 91, 182], "block_hours": [4, 24]}


def run_naive(view: pd.DataFrame, windows: list[Window], grid: dict = NAIVE_GRID) -> dict:
    """Target of the same half-hour 7 days earlier, plus quantiles of that rule's
    errors over the ``window_days`` ending D-2, pooled in blocks of hours. There
    is nothing to fit, so ``fit_end`` plays no part."""
    feats = build_features(view)
    point = feats["price_lag7d"].fillna(feats["price_week_mean"]).fillna(feats["price_d2_mean"])
    error = (view[TARGET] - point).to_numpy()
    day = pd.to_datetime(view["settlement_date"])
    day_no = ((day - day.min()).dt.days).to_numpy()
    slot = local_slot(view["start_utc"]).to_numpy()
    out = {}
    for cfg in _product(grid):
        block = slot // (2 * cfg["block_hours"])
        members = {b: np.flatnonzero((block == b) & np.isfinite(error)) for b in np.unique(block)}
        cache: dict[tuple[int, int], np.ndarray] = {}
        for w in windows:
            rows = np.flatnonzero(in_days(view, w.start, w.end))
            spread = np.full((len(rows), len(QUANTILES)), np.nan)
            for k, i in enumerate(rows):
                key = (day_no[i], block[i])
                if key not in cache:
                    days_b = day_no[members[block[i]]]
                    lo, hi = np.searchsorted(days_b, [day_no[i] - 1 - cfg["window_days"],
                                                      day_no[i] - 1])
                    past = error[members[block[i]][lo:hi]]
                    cache[key] = (np.quantile(past, QUANTILES) if len(past)
                                  else np.full(len(QUANTILES), np.nan))
                spread[k] = cache[key]
            out[w.name, config_id(**cfg)] = point.to_numpy()[rows, None] + spread
    return out


# ------------------------------------------------------------------- LightGBM
LIGHTGBM_GRID = {"target_mode": ["level", "anomaly"], "num_leaves": [15, 63],
                 "min_data_in_leaf": [100, 500]}
LIGHTGBM_ROUNDS = [100, 200, 500, 1000]


def _anchor(feats: pd.DataFrame, target_mode: str) -> np.ndarray:
    if target_mode == "level":
        return np.zeros(len(feats))
    return feats["price_week_mean"].fillna(feats["price_d2_mean"]).fillna(0.0).to_numpy()


def _fit_lightgbm(job):
    """One booster per quantile on one window; predictions at several tree counts."""
    # Imported here: LightGBM and torch each load their own OpenMP runtime, and
    # having both in one process can segfault on macOS.
    import lightgbm as lgb

    window, cfg, rounds, x_fit, y_fit, x_new = job
    params = {"objective": "quantile", "learning_rate": 0.03,
              "num_leaves": cfg["num_leaves"], "min_data_in_leaf": cfg["min_data_in_leaf"],
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 1.0, "seed": 7, "verbosity": -1, "deterministic": True,
              "force_row_wise": True, "num_threads": 1}
    q = np.empty((len(rounds), len(x_new), len(QUANTILES)))
    for k, level in enumerate(QUANTILES):
        booster = lgb.train({**params, "alpha": float(level)}, lgb.Dataset(x_fit, y_fit),
                            num_boost_round=max(rounds))
        for i, n in enumerate(rounds):
            q[i, :, k] = booster.predict(x_new, num_iteration=n)
    return window, cfg, q


def run_lightgbm(view: pd.DataFrame, windows: list[Window], grid: dict = LIGHTGBM_GRID,
                 rounds: list[int] = LIGHTGBM_ROUNDS) -> dict:
    """One model per quantile. The tree count is part of the configuration, so
    nothing is early-stopped on the days being scored."""
    feats = build_features(view)
    jobs, anchors = [], {}
    for w, cfg in itertools.product(windows, _product(grid)):
        anchor = anchors.setdefault(cfg["target_mode"], _anchor(feats, cfg["target_mode"]))
        y = view[TARGET].to_numpy() - anchor
        fit = in_days(view, FIT_START, w.fit_end) & np.isfinite(y)
        jobs.append((w, cfg, rounds, feats[fit], y[fit], feats[in_days(view, w.start, w.end)]))
    out = {}
    for w, cfg, q in _pool_map(_fit_lightgbm, jobs):
        add = anchors[cfg["target_mode"]][in_days(view, w.start, w.end), None]
        for i, n in enumerate(rounds):
            out[w.name, config_id(**cfg, rounds=n)] = np.sort(q[i] + add, axis=1)
    return out


# -------------------------------------------------------------------- SARIMAX
SARIMAX_GRID = {"order": [((1, 0, 0), (1, 0, 0, 7)), ((1, 0, 1), (1, 0, 1, 7))],
                "transform": ["none", "asinh"]}
BURN_IN = 30


def _order_text(order, seasonal) -> str:
    return "({})x({})".format(",".join(map(str, order)), ",".join(map(str, seasonal)))


def two_step_forecast(result) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of y[t] given y up to t-2, for every t, at fixed
    parameters. (y[D-1] is not fully known when day D is forecast.)"""
    f = result.filter_results
    T, Z = f.transition[:, :, 0], f.design[:, :, 0]
    RQR = f.selection[:, :, 0] @ f.state_cov[:, :, 0] @ f.selection[:, :, 0].T
    n = f.nobs

    def at(a, t):
        return a[..., t] if a.shape[-1] > 1 else a[..., 0]

    mean, var = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(1, n):
        a = T @ f.predicted_state[:, t - 1] + at(f.state_intercept, t - 1)
        P = T @ f.predicted_state_cov[:, :, t - 1] @ T.T + RQR
        mean[t] = (Z @ a + at(f.obs_intercept, t))[0]
        var[t] = (Z @ P @ Z.T)[0, 0] + f.obs_cov[0, 0, 0]
    return mean, var


def sarimax_design(view: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray, dict]:
    """Days, target (days x 48) and the regressors as {name: days x 48}: the
    shared inputs and the D-1 morning target. A missing value repeats the last
    day's."""
    price = daily_by_slot(view, TARGET)
    work = view[["start_utc", "settlement_date"]].join(shared_inputs(view))
    work["price_d1_morning"] = build_features(view)["price_d1_morning"]
    exog = {}
    for c in [*SHARED, "price_d1_morning"]:
        wide = daily_by_slot(work, c)
        if c in ("price_d1_morning", "is_saturday", "is_sunday", "is_holiday"):
            wide = wide.T.ffill().bfill().T  # one value per day: fill the skipped hour
        exog[c] = wide.ffill().to_numpy()
    return price.index, price.to_numpy(), exog


def _fit_sarimax_slot(job):
    """One half-hour's daily series: fit and forecast each window in turn,
    starting each fit from the previous window's parameters."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    slot, (order, seasonal), transform, y, X, names, spans = job
    out, previous = [], None
    for window, n_fit, first, last in spans:
        # Scaling comes from the fit days alone.
        y_fit = y[:n_fit][np.isfinite(y[:n_fit])]
        q1, centre, q3 = np.quantile(y_fit, [0.25, 0.5, 0.75])
        scale = max((q3 - q1) / 1.349, 1.0)

        def forward(v):
            z = (v - centre) / scale
            return np.arcsinh(z) if transform == "asinh" else z

        Xw = X[:last].copy()
        j = names.index("price_d1_morning")
        Xw[:, j] = forward(Xw[:, j])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-missing columns
            mu, sd = np.nanmean(Xw[:n_fit], axis=0), np.nanstd(Xw[:n_fit], axis=0)
        use = np.isfinite(sd) & (sd > 1e-9)  # constant in the fit days: no information
        Xw = np.nan_to_num((Xw[:, use] - mu[use]) / sd[use])
        yw = forward(y[:last])

        attempts = [(order, seasonal, "lbfgs"), (order, seasonal, "powell"),
                    ((1, 0, 0), (0, 0, 0, 0), "lbfgs")]
        for attempt, (o, s, method) in enumerate(attempts):
            kw = dict(order=o, seasonal_order=s, trend="c",
                      enforce_stationarity=True, enforce_invertibility=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SARIMAX(yw[:n_fit], exog=Xw[:n_fit], **kw)
                start = previous if (attempt == 0 and previous is not None
                                     and len(previous) == len(model.param_names)) else None
                res = model.fit(start_params=start, disp=False, maxiter=500, method=method)
                full = SARIMAX(yw, exog=Xw, **kw).filter(res.params)
                mean, var = two_step_forecast(full)
            # The optimiser can report success on a diverged solution.
            fitted = var[BURN_IN:n_fit]
            if np.all((fitted > 0) & (fitted < 1e3)) and np.isfinite(mean[BURN_IN:n_fit]).all():
                break
        else:
            raise RuntimeError(f"SARIMAX diverged: slot {slot}, window {window}")
        previous = res.params if attempt < 2 else None

        z = (yw[:n_fit] - mean[:n_fit]) / np.sqrt(var[:n_fit])
        z = z[BURN_IN:]
        levels = {"gaussian": norm.ppf(QUANTILES),
                  "empirical": np.quantile(z[np.isfinite(z)], QUANTILES)}
        quantiles = {}
        for kind, shift in levels.items():
            v = mean[first:last, None] + np.sqrt(var[first:last, None]) * shift
            quantiles[kind] = centre + scale * (np.sinh(v) if transform == "asinh" else v)
        out.append((window, quantiles, bool(res.mle_retvals["converged"]), attempt == 2,
                    [n for n, u in zip(names, use) if u]))
    return slot, (order, seasonal), transform, out


def run_sarimax(view: pd.DataFrame, windows: list[Window], grid: dict = SARIMAX_GRID,
                diagnostics: list | None = None) -> dict:
    """48 regressions with SARIMA errors, one per local half-hour."""
    days, y, exog = sarimax_design(view)
    names = list(exog)
    first_fit = int((days < FIT_START).sum())
    ordered = sorted(windows, key=lambda w: w.fit_end)
    # (window, number of fit days, first and one-past-last forecast day), counted
    # from the first fit day.
    spans = [(w.name,
              int((days <= w.fit_end).sum()) - first_fit,
              int((days < w.start).sum()) - first_fit,
              int((days <= w.end).sum()) - first_fit) for w in ordered]
    jobs = []
    for cfg, s in itertools.product(_product(grid), range(48)):
        X = np.column_stack([exog[c][first_fit:, s] for c in names])
        jobs.append((s, cfg["order"], cfg["transform"], y[first_fit:, s], X, names, spans))

    slot = local_slot(view["start_utc"]).to_numpy()
    day = pd.to_datetime(view["settlement_date"])
    where = {w.name: np.flatnonzero(in_days(view, w.start, w.end)) for w in windows}
    first_day = {name: first for name, _, first, _ in spans}
    out: dict = {}
    for s, (order, seasonal), transform, results in _pool_map(_fit_sarimax_slot, jobs):
        for window, quantiles, converged, fallback, used in results:
            rows = where[window]
            mine = np.flatnonzero(slot[rows] == s)
            t = days.get_indexer(day.iloc[rows[mine]]) - first_fit - first_day[window]
            for kind, values in quantiles.items():
                key = window, config_id(order=_order_text(order, seasonal),
                                        transform=transform, residuals=kind)
                if key not in out:
                    out[key] = np.full((len(rows), len(QUANTILES)), np.nan)
                out[key][mine] = values[t]
            if diagnostics is not None:
                diagnostics.append({"window": window, "slot": s,
                                    "order": _order_text(order, seasonal),
                                    "transform": transform, "converged": converged,
                                    "fallback": fallback, "regressors": used})
    return out


# -------------------------------------------------------------------- Chronos
CHRONOS_MODEL = "amazon/chronos-2"
CHRONOS_GRID = {"context_days": [14, 56, 170]}
CHRONOS_COVARIATES = [*SHARED, "slot"]


@lru_cache(maxsize=1)
def _chronos_pipeline():
    import torch
    from chronos import BaseChronosPipeline

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return BaseChronosPipeline.from_pretrained(CHRONOS_MODEL, device_map=device)


def context_end(df: pd.DataFrame, day: pd.Timestamp) -> int:
    """Index of the first period NOT usable as history for delivery day ``day``:
    the first one starting at or after D-1 08:00 UK."""
    limit = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=8)).tz_localize(LONDON)
    return int(df["start_utc"].searchsorted(limit.tz_convert("UTC")))


def run_chronos(view: pd.DataFrame, windows: list[Window], grid: dict = CHRONOS_GRID,
                batch_size: int = 32) -> dict:
    """Zero-shot Chronos-2: forecast from D-1 08:00 to the end of D, keep D. Its
    weights are never trained here, so ``fit_end`` plays no part."""
    pipe = _chronos_pipeline()
    target = view[TARGET].to_numpy(dtype=np.float32)
    # Forward fill only: a backward fill would copy later values into the past.
    cov = build_features(view)[CHRONOS_COVARIATES].ffill().to_numpy(dtype=np.float32)
    day = pd.to_datetime(view["settlement_date"])
    out = {}
    for cfg, w in itertools.product(_product(grid), windows):
        jobs = []
        for d in pd.date_range(w.start, w.end):
            rows = np.flatnonzero((day == d).to_numpy())
            if not len(rows):
                continue
            a = context_end(view, d)
            lo, end = max(0, a - cfg["context_days"] * 48), rows[-1] + 1
            item = {"target": target[lo:a],
                    "past_covariates": {c: cov[lo:a, j] for j, c in enumerate(CHRONOS_COVARIATES)},
                    "future_covariates": {c: cov[a:end, j]
                                          for j, c in enumerate(CHRONOS_COVARIATES)}}
            jobs.append((rows, a, end - a, item))

        values = np.full((len(view), len(QUANTILES)), np.nan)
        for horizon in sorted({j[2] for j in jobs}):  # 80 normally; 78/82 at clock changes
            same = [j for j in jobs if j[2] == horizon]
            quantiles, _ = pipe.predict_quantiles(
                [j[3] for j in same], prediction_length=horizon,
                quantile_levels=[float(q) for q in QUANTILES],
                # Chronos counts every covariate as a series; shrink for long contexts.
                batch_size=max(15, batch_size * 15 * 28 // max(cfg["context_days"], 28)))
            for (rows, a, _, _), q in zip(same, quantiles):
                values[rows] = q[0].float().cpu().numpy()[rows - a]
        out[w.name, config_id(**cfg)] = np.sort(values[in_days(view, w.start, w.end)], axis=1)
    return out


# -------------------------------------------------------------- one interface
RUNNERS = {"seasonal_naive": run_naive, "lightgbm": run_lightgbm,
           "sarimax": run_sarimax, "chronos": run_chronos}


def forecast(df: pd.DataFrame, model: str, target: str, windows: list[Window], **kw) -> dict:
    """Price quantiles from ``model`` fitted to ``target`` ("price" or "spread")."""
    for w in windows:
        check(w)
    view, offset = model_view(df, target)
    raw = RUNNERS[model](view, windows, **kw)
    add = {w.name: offset[in_days(view, w.start, w.end), None] for w in windows}
    return {(name, cfg): q + add[name] for (name, cfg), q in raw.items()}
