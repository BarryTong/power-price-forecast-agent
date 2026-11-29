"""Convert NESO publication stamps to UTC.

NESO changed the clock behind two feeds during June 2026: stamps were UK local
time before the change and UTC after it. Neither file says so in the values
(one even carries a ``Z`` suffix in both periods). The evidence is in
``tests/test_neso_time.py``.

Usage:  uv run python -m power_price_forecast_agent.neso_time   # print the evidence
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .timeutils import LONDON, UTC

# Embedded forecast `Forecast_Datetime`: the old feed (issued at :12) and the new
# one (about :54) overlap on 2026-06-12; the first UTC stamp is 11:54.
EMBEDDED_UTC_FROM = pd.Timestamp("2026-06-12 11:30")
# Demand forecast `Publish_Datetime`: first summer stamp an hour early.
DEMAND_UTC_FROM = pd.Timestamp("2026-06-25 00:00")

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


def naive(stamps: pd.Series) -> pd.Series:
    """The clock reading as written, ignoring any ``Z`` suffix."""
    t = pd.to_datetime(stamps, format="mixed")
    return t if t.dt.tz is None else t.dt.tz_convert(UTC).dt.tz_localize(None)


def to_utc(stamps: pd.Series, utc_from: pd.Timestamp) -> pd.Series:
    """Stamps before ``utc_from`` are UK clock time, later ones already UTC.

    The repeated autumn hour is read as its second (GMT) occurrence, the later
    instant, so a forecast can never look available earlier than it was.
    """
    t = naive(stamps)
    local = t.dt.tz_localize(LONDON, ambiguous=False, nonexistent="shift_forward").dt.tz_convert(UTC)
    return local.where(t < utc_from, t.dt.tz_localize(UTC))


def embedded_to_utc(stamps: pd.Series) -> pd.Series:
    return to_utc(stamps, EMBEDDED_UTC_FROM)


def demand_publish_to_utc(stamps: pd.Series) -> pd.Series:
    return to_utc(stamps, DEMAND_UTC_FROM)


# ------------------------------------------------------------------- evidence
def embedded_evidence() -> pd.DataFrame:
    """Saved vintages with the offset between each stamp and its first target
    half-hour (which NESO labels in GMT), under three readings of the stamp."""
    df = pd.read_csv(FIXTURES / "neso_embedded_stamps.csv")
    stamp, target = naive(df["stamp"]), naive(df["first_target_gmt"])
    as_utc = stamp.dt.tz_localize(UTC)
    target = target.dt.tz_localize(UTC)
    df["bst"] = [t.utcoffset().total_seconds() > 0 for t in as_utc.dt.tz_convert(LONDON)]
    df["feed"] = (stamp >= EMBEDDED_UTC_FROM).map({False: "before switch", True: "after switch"})
    df["lag_if_utc_min"] = (as_utc - target).dt.total_seconds() / 60
    local = stamp.dt.tz_localize(LONDON, ambiguous=False, nonexistent="shift_forward")
    df["lag_if_local_min"] = (local - target).dt.total_seconds() / 60
    df["lag_converted_min"] = (embedded_to_utc(df["stamp"]) - target).dt.total_seconds() / 60
    return df


def demand_evidence() -> pd.DataFrame:
    """One publication per delivery day: its clock reading."""
    df = pd.read_csv(FIXTURES / "neso_demand_publish_stamps.csv")
    stamp = naive(df["Publish_Datetime"])
    return pd.DataFrame({
        "delivery_date": pd.to_datetime(df["Date"], format="mixed"),
        "clock": stamp.dt.strftime("%H:%M"),
        "published_on": stamp.dt.normalize(),
        "utc": demand_publish_to_utc(df["Publish_Datetime"]),
    })


def main() -> None:
    e = embedded_evidence()
    season = e[e["case"] == "season"]
    print("Embedded forecast: minutes from stamp to first target half-hour (median)")
    print(season.groupby(["feed", "bst"])[["lag_if_utc_min", "lag_if_local_min",
                                           "lag_converted_min"]].median().round(0).to_string())
    print("\nClock-change nights: stamps issued 00:00-04:00 and rows in each forecast")
    night = e[e["case"] == "clock_change"]
    for day, g in night.groupby(night["stamp"].str[:10]):
        print(f"  {day}: " + ", ".join(f"{s[11:16]} ({n})" for s, n in zip(g["stamp"], g["n"])))
    d = demand_evidence()
    d = d[d["delivery_date"].between("2025-11-01", "2026-11-28")]
    print("\nDemand forecast: most common publish clock time by month")
    print(d.groupby(d["delivery_date"].dt.strftime("%Y-%m"))["clock"]
          .agg(lambda s: s.mode().iloc[0]).to_string())


if __name__ == "__main__":
    main()
