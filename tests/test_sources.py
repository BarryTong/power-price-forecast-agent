from datetime import date, datetime

import pandas as pd

from power_price_forecast_agent.build_week import describe
from power_price_forecast_agent.sources import gas_day, latest_daily_forecast, sap_known_at
from power_price_forecast_agent.timeutils import UTC


def test_latest_daily_forecast_ignores_later_publications() -> None:
    rows = pd.DataFrame({
        "publishTime": ["2026-10-30T08:00:00Z", "2026-10-30T23:00:00Z", "2026-10-31T11:00:00Z"],
        "forecastDate": ["2026-11-01"] * 3,
        "surplus": [1, 2, 3],
    })
    got = latest_daily_forecast(rows, date(2026, 11, 1), datetime(2026, 10, 31, 10, tzinfo=UTC))
    assert got["surplus"] == 2


def test_sap_known_at_uses_only_published_values() -> None:
    sap = pd.DataFrame({
        "gas_day": [date(2026, 10, 29), date(2026, 10, 29), date(2026, 10, 30), date(2026, 10, 31)],
        "published_utc": pd.to_datetime(
            ["2026-10-30 11:40", "2026-10-31 11:40", "2026-10-31 11:40", "2026-11-01 11:40"], utc=True),
        "sap_gbp_per_mwh_th": [80.0, 81.0, 82.0, 83.0],
    })
    # D = 2026-11-01: cut-off 31 Oct 10:00, before that day's 11:40 publication.
    got = sap_known_at(sap, datetime(2026, 10, 31, 10, tzinfo=UTC))
    assert (got["gas_day"], got["sap_gbp_per_mwh_th"]) == (date(2026, 10, 29), 80.0)


def test_gas_day_starts_0500_uk() -> None:
    t = pd.Series(pd.to_datetime(["2026-11-02 04:30", "2026-11-02 05:00",  # GMT
                                  "2026-07-02 03:30", "2026-07-02 04:00"], utc=True))  # BST
    assert gas_day(t).tolist() == [date(2026, 11, 1), date(2026, 11, 2),
                                   date(2026, 7, 1), date(2026, 7, 2)]


def test_interconnector_description_states_sign() -> None:
    role, source, text = describe("gen_intnsl_mw")
    assert (role, source) == ("actual", "Elexon FUELHH")
    assert "Norway" in text and "+ = import into GB" in text
