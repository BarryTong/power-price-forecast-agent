"""Every model, target and evaluation scheme: same inputs, nothing from the future.

The models are run through ``models.forecast``, the function the experiment
calls. Chronos is replaced by a recorder that keeps exactly what it is handed;
the real model is a deterministic function of that.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from power_price_forecast_agent import models as m
from power_price_forecast_agent import windows as w
from power_price_forecast_agent.dataset import COLUMNS, NAME, OUT
from power_price_forecast_agent.features import (EXOG, GAS, PRICE_FEATURES, SHARED,
                                                 SPARK_FACTOR, TARGET, VIEW, build_features,
                                                 model_view)
from power_price_forecast_agent.metrics import QUANTILES
from power_price_forecast_agent.timeutils import LONDON, week_grid

MODELS = list(m.RUNNERS)
TARGETS = ["price", "spread"]
NOT_SHARED = [c for c, (role, _) in COLUMNS.items() if role in ("actual", "forecast", "lagged",
              "calendar", "target") and c not in EXOG and c != TARGET]
# A 46-period and a 50-period day both fall inside the table.
FIRST, LAST_FIT = date(2025, 9, 1), "2026-03-27"
WINDOW = m.Window("w", LAST_FIT, "2026-03-29", "2026-04-02")
SMALL = {
    "seasonal_naive": dict(grid={"window_days": [28], "block_hours": [4]}),
    "lightgbm": dict(grid={"target_mode": ["anomaly"], "num_leaves": [7],
                           "min_data_in_leaf": [100]}, rounds=[20]),
    "sarimax": dict(grid={"order": [((1, 0, 0), (0, 0, 0, 0))], "transform": ["asinh"]}),
    "chronos": dict(grid={"context_days": [28]}),
}


def table() -> pd.DataFrame:
    df = week_grid(FIRST, 220)
    rng = np.random.default_rng(0)
    slot = df["settlement_period"].to_numpy()
    for c in NOT_SHARED + EXOG:
        df[c] = rng.normal(100, 10, len(df))
    df["is_holiday"] = (pd.to_datetime(df["settlement_date"]).dt.day == 1).astype(float)
    df[TARGET] = 80 + 20 * np.sin(slot / 8) + 0.3 * (df["fc_demand_nd_da_mw"] - 100) \
        + rng.normal(0, 5, len(df))
    return df


class Recorder:
    """Stands in for the Chronos pipeline."""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def predict_quantiles(self, items, prediction_length, quantile_levels, batch_size):
        import types

        self.items += items
        out = []
        for item in items:
            base = np.nanmean(item["target"][-48:]) + sum(
                np.nan_to_num(v) for v in item["future_covariates"].values()) / 1000
            q = base[:, None] + np.arange(len(quantile_levels))[None, :]
            out.append([types.SimpleNamespace(
                float=lambda q=q: types.SimpleNamespace(
                    cpu=lambda q=q: types.SimpleNamespace(numpy=lambda q=q: q)))])
        return out, None


@pytest.fixture
def recorder(monkeypatch) -> Recorder:
    rec = Recorder()
    monkeypatch.setattr(m, "_chronos_pipeline", lambda: rec)
    return rec


def run(df, model, target, window=WINDOW) -> np.ndarray:
    """Every configuration's quantiles side by side (SARIMAX returns two)."""
    out = m.forecast(df, model, target, [window], **SMALL[model])
    return np.hstack([out[k] for k in sorted(out)])


def poison_after(df: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Change everything that is not knowable at the decision time of ``day``:
    target values from D-1 08:00, shared inputs of later delivery days, and every
    column no model is meant to see."""
    out = df.copy()
    boundary = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=8)).tz_localize(LONDON)
    out.loc[out["start_utc"] >= boundary.tz_convert("UTC"), TARGET] += 1000.0
    later = pd.to_datetime(out["settlement_date"]) > day
    for c in EXOG:
        out.loc[later, c] = out.loc[later, c] * 3 + 7
    for c in NOT_SHARED:
        out[c] = -1e6
    return out


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("day", ["2026-03-29", "2026-04-01"])
def test_no_future_information(model, target, day, recorder) -> None:
    df = table()
    day = pd.Timestamp(day)
    clean = run(df, model, target)
    poisoned = run(poison_after(df, day), model, target)
    rows = pd.to_datetime(df["settlement_date"][m.in_days(df, WINDOW.start, WINDOW.end)])
    rows = (rows == day).to_numpy()
    assert np.isfinite(clean[rows]).all()
    np.testing.assert_array_equal(clean[rows], poisoned[rows])


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("model", MODELS)
def test_columns_outside_the_shared_set_have_no_effect(model, target, recorder) -> None:
    df = table()
    other = df.copy()
    for c in NOT_SHARED:
        other[c] = np.random.default_rng(5).normal(0, 1e4, len(df))
    np.testing.assert_array_equal(run(df, model, target), run(other, model, target))
    assert set(model_view(df, target)[0].columns) == set(VIEW)
    assert not set(NOT_SHARED) & set(VIEW)


def test_the_unused_columns_are_the_realised_ones_and_others() -> None:
    assert {"niv_mwh", "demand_nd_mw", "gen_gas_mw", "ic_other_mw", "mid_volume_mwh"} <= set(NOT_SHARED)
    assert set(SHARED) - set(EXOG) == {"is_saturday", "is_sunday"}


# ----------------------------------------------------- what each model is given
@pytest.mark.parametrize("target", TARGETS)
def test_lightgbm_sarimax_and_chronos_get_the_same_inputs(target, recorder) -> None:
    df = table()
    view, _ = model_view(df, target)
    lightgbm = set(build_features(view).columns)
    assert lightgbm == set(PRICE_FEATURES) | set(SHARED) | {"slot"}

    _, _, exog = m.sarimax_design(view)
    assert set(exog) == set(SHARED) | {"price_d1_morning"}  # slot: one model per slot

    run(df, "chronos", target)
    for item in recorder.items:
        assert set(item["past_covariates"]) == set(SHARED) | {"slot"}
        assert set(item["future_covariates"]) == set(SHARED) | {"slot"}


@pytest.mark.parametrize("target", TARGETS)
def test_shared_values_are_identical_across_models(target, recorder) -> None:
    """Same numbers, not just same column names."""
    df = table()
    view, _ = model_view(df, target)
    feats = build_features(view)
    days, _, exog = m.sarimax_design(view)
    day = pd.Timestamp("2026-04-01")
    rows = (pd.to_datetime(df["settlement_date"]) == day).to_numpy()
    run(df, "chronos", target, m.Window("d", "2026-03-27", "2026-04-01", "2026-04-01"))
    item = recorder.items[-1]
    for c in SHARED:
        truth = df.loc[rows, c] if c in EXOG else feats.loc[rows, c]
        np.testing.assert_allclose(feats.loc[rows, c], truth)                       # LightGBM
        np.testing.assert_allclose(exog[c][days.get_loc(day)], truth)               # SARIMAX
        np.testing.assert_allclose(item["future_covariates"][c][-48:], truth, rtol=1e-6)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("model", ["lightgbm", "sarimax", "chronos"])
def test_shared_inputs_are_actually_used(model, target, recorder) -> None:
    df = table()
    other = df.copy()
    inside = m.in_days(df, WINDOW.start, WINDOW.end)
    other.loc[inside, "fc_demand_nd_da_mw"] += 60.0
    assert not np.array_equal(run(df, model, target), run(other, model, target))


def test_sarimax_drops_only_columns_that_are_constant_in_the_fit(recorder) -> None:
    df = table()
    df["fc_embedded_solar_mw"] = 0.0  # as at night
    seen: list = []
    m.forecast(df, "sarimax", "price", [WINDOW], diagnostics=seen, **SMALL["sarimax"])
    for d in seen:
        assert set(SHARED) | {"price_d1_morning"} == set(d["regressors"]) | {"fc_embedded_solar_mw"}


def test_spread_target_is_price_minus_twice_known_gas() -> None:
    df = table()
    view, offset = model_view(df, "spread")
    np.testing.assert_allclose(view[TARGET], df[TARGET] - SPARK_FACTOR * df[GAS])
    np.testing.assert_allclose(view[TARGET] + offset, df[TARGET])


def test_seasonal_naive_spread_moves_with_gas() -> None:
    """Price forecast = price 7 days ago + 2 x the change in known gas."""
    df = table()
    window = m.Window("d", "2026-03-27", "2026-04-01", "2026-04-01")
    base = run(df, "seasonal_naive", "spread", window)
    dearer = df.copy()
    dearer.loc[m.in_days(df, "2026-04-01", "2026-04-01"), GAS] += 5.0
    np.testing.assert_allclose(run(dearer, "seasonal_naive", "spread", window), base + 10.0)


# ---------------------------------------------------------- the three schemes
def test_every_window_stops_fitting_two_days_before_it_forecasts() -> None:
    for window in w.all_windows():
        m.check(window)
        assert (pd.Timestamp(window.start) - pd.Timestamp(window.fit_end)).days == 2


def test_check_rejects_a_fit_that_reaches_d_minus_1() -> None:
    with pytest.raises(ValueError):
        m.check(m.Window("bad", "2025-12-31", "2026-01-01", "2026-01-31"))


def test_cv_folds_are_ten_contiguous_blocks_in_time_order() -> None:
    folds = w.cv_folds()
    assert len(folds) == 10 and folds[-1].end == "2025-12-31"
    for a, b in zip(folds, folds[1:]):
        assert pd.Timestamp(b.start) - pd.Timestamp(a.end) == pd.Timedelta(days=1)
        assert b.fit_end > a.fit_end


def test_rolling_adds_one_month_at_each_step() -> None:
    months = w.rolling()
    assert [x.start for x in months] == [str(d.date()) for d in
                                         pd.date_range("2025-01-01", "2026-10-01", freq="MS")]
    for a, b in zip(months, months[1:]):
        assert pd.Timestamp(a.start) + pd.offsets.MonthBegin(1) == pd.Timestamp(b.start)


def test_settings_are_never_chosen_on_2026() -> None:
    names = w.series()
    for choose_on, test_on in w.SCHEMES.values():
        assert names[choose_on][2] <= "2025-12-31"
        assert names[test_on][1] >= "2026-01-01"


@pytest.mark.parametrize("model", ["lightgbm", "sarimax"])
def test_fit_ignores_everything_after_fit_end(model) -> None:
    """Two windows forecast the same day from the same fit days. Changing data
    after ``fit_end`` but before that day's cut-off may move the inputs, never
    the fit: checked by changing only rows the forecast of the day cannot see."""
    df = table()
    window = m.Window("w", "2026-02-27", "2026-04-01", "2026-04-01")
    other = df.copy()
    between = m.in_days(df, "2026-02-28", "2026-03-20")
    for c in EXOG:
        other.loc[between, c] = other.loc[between, c] * 2
    if model == "sarimax":  # its filter does read later rows, but not to fit
        a, b = [], []
        m.forecast(df, model, "price", [window], diagnostics=a, **SMALL[model])
        m.forecast(other, model, "price", [window], diagnostics=b, **SMALL[model])
        assert a == b
    else:
        np.testing.assert_array_equal(run(df, model, "price", window),
                                      run(other, model, "price", window))


# ------------------------------------------------------------- the real table
REAL = OUT / f"{NAME}.parquet"


@pytest.mark.skipif(not REAL.exists(), reason="run the dataset build first")
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("model", MODELS)
def test_no_future_information_on_the_real_table(model, target, recorder) -> None:
    df = pd.read_parquet(REAL)
    df["settlement_date"] = pd.to_datetime(df["settlement_date"]).dt.date
    window = m.Window("w", "2026-03-27", "2026-03-29", "2026-03-31")
    day = pd.Timestamp("2026-03-29")
    rows = (pd.to_datetime(df["settlement_date"][m.in_days(df, window.start, window.end)])
            == day).to_numpy()
    clean = run(df, model, target, window)[rows]
    poisoned = run(poison_after(df, day), model, target, window)[rows]
    assert clean.shape == (46, len(QUANTILES) * (2 if model == "sarimax" else 1))  # two error kinds
    np.testing.assert_array_equal(clean, poisoned)
