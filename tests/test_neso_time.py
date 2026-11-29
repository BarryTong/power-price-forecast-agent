"""Which clock do NESO's publication stamps use? Evidence saved from the NESO
data portal, and checks of the conversion built on it.
"""

import pandas as pd
import pytest

from power_price_forecast_agent import neso_time as nt


@pytest.fixture(scope="module")
def embedded() -> pd.DataFrame:
    return nt.embedded_evidence()


def _season_lag(e: pd.DataFrame, feed: str, column: str) -> dict[bool, float]:
    g = e[(e["case"] == "season") & (e["feed"] == feed)]
    return g.groupby("bst")[column].median().to_dict()


def test_embedded_before_switch_is_not_utc(embedded) -> None:
    """Read as UTC, the stamp-to-first-target offset jumps 60 minutes with BST."""
    lag = _season_lag(embedded, "before switch", "lag_if_utc_min")
    assert lag[True] - lag[False] == pytest.approx(60, abs=2)


def test_embedded_before_switch_is_uk_local(embedded) -> None:
    lag = _season_lag(embedded, "before switch", "lag_if_local_min")
    assert lag[True] == pytest.approx(lag[False], abs=2)


def test_embedded_after_switch_is_utc(embedded) -> None:
    utc = _season_lag(embedded, "after switch", "lag_if_utc_min")
    local = _season_lag(embedded, "after switch", "lag_if_local_min")
    assert utc[True] == pytest.approx(utc[False], abs=8)
    assert abs(local[True] - local[False]) > 50  # reading it as local would be wrong


def test_embedded_skips_the_hour_that_does_not_exist_locally(embedded) -> None:
    """Hourly forecasts, yet nothing stamped 01:xx on spring clock-change nights."""
    night = embedded[embedded["case"] == "clock_change"]
    for day in ["2024-03-31", "2025-03-30", "2026-03-29"]:
        hours = set(night[night["stamp"].str.startswith(day)]["stamp"].str[11:13])
        assert {"00", "02", "03"} <= hours and "01" not in hours


@pytest.mark.parametrize("day", ["2024-10-27", "2025-10-26"])
def test_embedded_autumn_night_has_two_hours_between_0112_and_0212(embedded, day) -> None:
    """Each forecast has two fewer half-hours per elapsed hour. From 01:12 to
    02:12 it loses four: the clock was put back in between."""
    n = embedded[embedded["case"] == "clock_change"].set_index("stamp")["n"]
    n = {k[11:13]: v for k, v in n.items() if k.startswith(day)}
    assert (n["00"] - n["01"], n["01"] - n["02"], n["02"] - n["03"]) == (2, 4, 2)


def test_converted_embedded_stamps_have_one_offset_per_feed(embedded) -> None:
    for feed in ["before switch", "after switch"]:
        lag = _season_lag(embedded, feed, "lag_converted_min")
        assert lag[True] == pytest.approx(lag[False], abs=8)


def test_demand_publish_time_moves_with_utc_after_switch() -> None:
    """After the switch the summer stamp reads an hour early and returns to the
    old reading on the day the clocks go back: the signature of a UTC stamp."""
    d = nt.demand_evidence()
    clock = d.set_index("published_on")["clock"]
    assert clock["2026-05-15"] == "09:33"   # summer, before: UK local
    assert clock["2026-07-15"] == "08:33"   # summer, after: UTC
    assert clock["2026-10-24"] == "08:33"   # last day of BST
    assert clock["2026-10-25"] == "09:33"   # first day of GMT
    utc = d.set_index("published_on")["utc"]
    for day in ["2026-05-15", "2026-07-15", "2026-10-24"]:
        assert utc[day].strftime("%H:%M") == "08:33"  # same job, same instant


@pytest.mark.parametrize("stamp, expected", [
    ("2025-01-15T09:12:00", "2025-01-15 09:12"),   # winter, local = UTC
    ("2025-07-15T09:12:00", "2025-07-15 08:12"),   # summer, local is UTC+1
    ("2025-07-15T09:12:00Z", "2025-07-15 08:12"),  # a Z suffix changes nothing
    ("2025-03-30T00:59:00", "2025-03-30 00:59"),   # just before spring forward
    ("2025-03-30T02:00:00", "2025-03-30 01:00"),   # just after
    ("2025-10-26T01:30:00", "2025-10-26 01:30"),   # repeated hour: later instant
    ("2026-07-15T09:12:00", "2026-07-15 09:12"),   # after the switch: already UTC
    ("2026-11-15T09:12:00", "2026-11-15 09:12"),
])
def test_conversion(stamp: str, expected: str) -> None:
    got = nt.embedded_to_utc(pd.Series([stamp])).iloc[0]
    assert got == pd.Timestamp(expected, tz="UTC")
