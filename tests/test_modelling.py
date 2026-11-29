from datetime import date

import numpy as np
import pandas as pd
import pytest

from power_price_forecast_agent.battery import Battery, dispatch, revenue
from power_price_forecast_agent.dataset import latest_before_cutoff
from power_price_forecast_agent.features import EXOG, TARGET, build_features
from power_price_forecast_agent.metrics import QUANTILES, crps, pinball
from power_price_forecast_agent.models import context_end, two_step_forecast
from power_price_forecast_agent.timeutils import LONDON, week_grid


def _table(days: int = 60) -> pd.DataFrame:
    df = week_grid(date(2026, 3, 1), days)  # includes the 46-period day
    rng = np.random.default_rng(0)
    for c in [TARGET, *EXOG]:
        df[c] = rng.normal(100, 10, len(df))
    return df


def _local(stamp: str) -> pd.Timestamp:
    return pd.Timestamp(stamp).tz_localize(LONDON).tz_convert("UTC")


@pytest.mark.parametrize("day", [date(2026, 4, 10), date(2026, 3, 30)])
def test_no_target_after_the_boundary_reaches_day_d(day: date) -> None:
    df = _table()
    boundary = _local(f"{day} 08:00") - pd.Timedelta(days=1)
    later = df.copy()
    later.loc[later["start_utc"] >= boundary, TARGET] += 1000.0
    rows = df["settlement_date"] == day
    pd.testing.assert_frame_equal(build_features(df)[rows], build_features(later)[rows])
    assert df["start_utc"].iloc[context_end(df, pd.Timestamp(day))] == boundary


def test_morning_of_d_minus_1_is_used() -> None:
    df = _table()
    day = date(2026, 4, 10)
    earlier = df.copy()
    earlier.loc[earlier["start_utc"] == _local("2026-04-09 07:30"), TARGET] += 1000.0
    rows = df["settlement_date"] == day
    assert (build_features(earlier)[rows]["price_d1_morning"]
            > build_features(df)[rows]["price_d1_morning"]).all()


def test_latest_before_cutoff_drops_later_vintages() -> None:
    d = date(2026, 4, 10)
    df = pd.DataFrame({"settlement_date": [d] * 3,
                       "issued_utc": pd.to_datetime(["2026-04-09 07:00", "2026-04-09 08:00",
                                                     "2026-04-09 12:00"], utc=True),
                       "v": [1, 2, 3]})
    cutoff = {d: pd.Timestamp("2026-04-09 09:00", tz="UTC")}
    assert latest_before_cutoff(df, ["settlement_date"], cutoff)["v"].tolist() == [2]


def test_pinball_and_crps_hand_computed() -> None:
    y = np.array([10.0])
    q = np.array([[8.0, 12.0]])
    assert pinball(y, q, np.array([0.1, 0.9])).tolist() == [[pytest.approx(0.2), pytest.approx(0.2)]]
    # A point forecast (all quantiles equal) has CRPS = absolute error.
    point = np.full((1, len(QUANTILES)), 7.0)
    assert crps(y, point)[0] == pytest.approx(3.0, rel=1e-4)


def test_two_step_forecast_matches_statsmodels() -> None:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 2))
    y = X @ [2.0, -1.0] + rng.normal(size=80)
    model = SARIMAX(y, exog=X, order=(2, 0, 1), seasonal_order=(1, 0, 1, 7), trend="c")
    res = model.filter([0.5, 2.0, -1.0, 0.3, 0.1, 0.2, 0.2, 0.1, 1.0])
    mean, var = two_step_forecast(res)
    for t in (30, 55, 79):
        ref = res.get_prediction(start=t - 1, end=t, dynamic=0, exog=None)
        assert mean[t] == pytest.approx(ref.predicted_mean[1])
        assert var[t] == pytest.approx(ref.var_pred_mean[1])


def test_battery_buys_low_sells_high_within_limits() -> None:
    battery = Battery(power_mw=10, energy_mwh=10, charge_eff=1.0, discharge_eff=1.0,
                      max_cycles_per_day=1.0, start_soc=0.0)
    prices = np.array([10.0, 10.0, 100.0, 100.0])
    charge, discharge = dispatch(prices, battery)
    np.testing.assert_allclose(charge, [10, 10, 0, 0])
    np.testing.assert_allclose(discharge, [0, 0, 10, 10])
    assert revenue(charge, discharge, prices) == pytest.approx(900.0)


def test_battery_does_not_trade_an_unpriced_period() -> None:
    prices = np.array([10.0, np.nan, 100.0, 100.0])
    charge, discharge = dispatch(prices, tradable=np.isfinite(prices))
    assert charge[1] == 0 and discharge[1] == 0


def test_demand_fallback_uses_nothing_newer_than_a_week_of_outturn() -> None:
    from power_price_forecast_agent.dataset import demand_fallback
    from power_price_forecast_agent.timeutils import week_grid
    df = week_grid(date(2025, 10, 20), 21)  # holds a 50-period day
    for k, c in enumerate(["demand_nd_mw", "gen_solar_mw", "emb_wind",
                           "fc_embedded_wind_mw", "fc_embedded_solar_mw"]):
        df[c] = 1000.0 * (k + 1) + df.index
    day = date(2025, 11, 3)
    on_day = df["settlement_date"] == day
    later = df.copy()
    newer = later["settlement_date"] > date(2025, 10, 27)
    later.loc[newer, ["demand_nd_mw", "gen_solar_mw", "emb_wind"]] = -1e9
    clean = demand_fallback(df)[on_day]
    pd.testing.assert_series_equal(clean, demand_fallback(later)[on_day])
    week_ago = df[df["settlement_date"] == date(2025, 10, 27)].reset_index(drop=True)
    today = df[on_day].reset_index(drop=True)
    expected = (week_ago.demand_nd_mw + week_ago.gen_solar_mw + week_ago.emb_wind
                - today.fc_embedded_wind_mw - today.fc_embedded_solar_mw)
    np.testing.assert_allclose(clean.to_numpy(), expected.to_numpy())
