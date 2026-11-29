"""GB settlement-period calendar and decision-time helpers.

Conventions
-----------
* A GB settlement day runs 00:00-24:00 Europe/London local time.
  It has 48 half-hourly settlement periods (SP), 46 on the spring clock-change
  day and 50 on the autumn one.
* SP n starts at local midnight + (n - 1) * 30 min, measured in elapsed time
  (UTC), not wall-clock time. So all arithmetic is done in UTC.
* All stored timestamps are tz-aware UTC.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

UTC = ZoneInfo("UTC")
LONDON = ZoneInfo("Europe/London")
SP_LENGTH = timedelta(minutes=30)

# Decision (information cut-off) time for delivery day D: D-1 at this local time.
# 10:00 UK keeps NESO's day-ahead demand forecast (published ~09:30 UK) and is
# before the GB day-ahead auctions have results. Change it here and nowhere else.
DECISION_LOCAL_TIME = time(10, 0)
DECISION_DAYS_BEFORE = 1


def local_midnight_utc(settlement_date: date) -> datetime:
    """UTC instant of 00:00 Europe/London on ``settlement_date``."""
    return datetime.combine(settlement_date, time(0, 0), tzinfo=LONDON).astimezone(UTC)


def periods_in_day(settlement_date: date) -> int:
    """Number of settlement periods in a GB settlement day (46, 48 or 50)."""
    start = local_midnight_utc(settlement_date)
    end = local_midnight_utc(settlement_date + timedelta(days=1))
    return int((end - start) / SP_LENGTH)


def sp_start_utc(settlement_date: date, settlement_period: int) -> datetime:
    """UTC start of settlement period ``settlement_period`` (1-based)."""
    n = periods_in_day(settlement_date)
    if not 1 <= settlement_period <= n:
        raise ValueError(f"SP {settlement_period} out of range 1..{n} for {settlement_date}")
    return local_midnight_utc(settlement_date) + (settlement_period - 1) * SP_LENGTH


def decision_time_utc(settlement_date: date) -> datetime:
    """Information cut-off (UTC) for delivery on ``settlement_date``."""
    d = settlement_date - timedelta(days=DECISION_DAYS_BEFORE)
    return datetime.combine(d, DECISION_LOCAL_TIME, tzinfo=LONDON).astimezone(UTC)


def week_grid(start: date, days: int = 7) -> pd.DataFrame:
    """Every settlement period from ``start`` for ``days`` settlement days."""
    rows = []
    for i in range(days):
        d = start + timedelta(days=i)
        for sp in range(1, periods_in_day(d) + 1):
            rows.append(
                {"settlement_date": d, "settlement_period": sp, "start_utc": sp_start_utc(d, sp)}
            )
    df = pd.DataFrame(rows)
    df["start_utc"] = pd.to_datetime(df["start_utc"], utc=True)
    return df
