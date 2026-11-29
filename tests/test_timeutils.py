from datetime import date, datetime

import pandas as pd

from power_price_forecast_agent.sources import hourly_to_half_hourly
from power_price_forecast_agent.timeutils import (
    UTC,
    decision_time_utc,
    periods_in_day,
    sp_start_utc,
    week_grid,
)


def test_periods_in_day_handles_clock_changes() -> None:
    assert periods_in_day(date(2026, 11, 2)) == 48
    assert periods_in_day(date(2026, 3, 29)) == 46  # spring forward
    assert periods_in_day(date(2026, 10, 25)) == 50  # fall back


def test_sp_start_utc_hand_computed() -> None:
    # Winter: local == UTC.
    assert sp_start_utc(date(2026, 11, 2), 1) == datetime(2026, 11, 2, 0, 0, tzinfo=UTC)
    assert sp_start_utc(date(2026, 11, 2), 48) == datetime(2026, 11, 2, 23, 30, tzinfo=UTC)
    # Summer: local midnight is 23:00 UTC the day before.
    assert sp_start_utc(date(2026, 7, 1), 1) == datetime(2026, 6, 30, 23, 0, tzinfo=UTC)
    # Autumn change day: SP50 starts 23:30 local GMT = 23:30 UTC; SP1 at 23:00 UTC day before.
    assert sp_start_utc(date(2026, 10, 25), 1) == datetime(2026, 10, 24, 23, 0, tzinfo=UTC)
    assert sp_start_utc(date(2026, 10, 25), 50) == datetime(2026, 10, 25, 23, 30, tzinfo=UTC)


def test_decision_time_is_d_minus_1_10_uk() -> None:
    assert decision_time_utc(date(2026, 11, 2)) == datetime(2026, 11, 1, 10, 0, tzinfo=UTC)
    assert decision_time_utc(date(2026, 7, 2)) == datetime(2026, 7, 1, 9, 0, tzinfo=UTC)


def test_week_grid_contiguous_half_hours() -> None:
    g = week_grid(date(2026, 10, 24), 3)  # spans the 50-period day
    assert len(g) == 48 + 50 + 48
    assert (g["start_utc"].diff().dropna() == pd.Timedelta(minutes=30)).all()


def test_hourly_to_half_hourly_hand_computed() -> None:
    t = pd.to_datetime(["2026-11-02T00:00", "2026-11-02T01:00", "2026-11-02T02:00"]).tz_localize(UTC)
    hourly = pd.DataFrame({"time_utc": t, "fc_temp_c_x": [0.0, 4.0, 8.0], "fc_ghi_wm2_x": [10.0, 20.0, 30.0]})
    sp = pd.Series(pd.to_datetime(["2026-11-02T00:00", "2026-11-02T00:30", "2026-11-02T01:00"]).tz_localize(UTC))
    out = hourly_to_half_hourly(hourly, sp)
    # temperature at midpoints 00:15, 00:45, 01:15 -> 1, 3, 5
    assert out["fc_temp_c_x"].tolist() == [1.0, 3.0, 5.0]
    # radiation: [00:00,00:30) and [00:30,01:00) -> value stamped 01:00; [01:00,01:30) -> 02:00
    assert out["fc_ghi_wm2_x"].tolist() == [20.0, 20.0, 30.0]
