"""Model inputs that respect the information boundary, shared by every model.

For delivery day D the decision time is D-1 10:00 UK. Every model is given the
same two things and nothing else:

* the history of the target (price or spread), as whole days up to D-2 plus the
  D-1 periods ending by 08:00 UK (two hours left for publication);
* the shared inputs ``SHARED``, which are fixed for D at the decision time.

Seasonal naive is the benchmark: it uses the target history only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .timeutils import LONDON

TARGET = "mid_price_gbp_per_mwh"
GAS = "known_gas_sap_gbp_per_mwh_th"
SPARK_FACTOR = 2.0  # thermal MWh of gas per MWh of power in the spread target
TARGETS = ("price", "spread")

# Table columns that are already fixed for day D at the decision time.
EXOG = ["fc_temp_c", "fc_wind100m_ms", "fc_ghi_wm2", "fc_demand_nd_da_mw", "fc_wind_bm_mw",
        "fc_embedded_wind_mw", "fc_embedded_solar_mw", "fc_surplus_daily_mw",
        "fc_margin_daily_mw", GAS, "is_holiday"]
SHARED = EXOG + ["is_saturday", "is_sunday"]
# Everything a model is allowed to see of the table.
VIEW = ["start_utc", "settlement_date", TARGET, *EXOG]
PRICE_FEATURES = ["price_lag2d", "price_lag7d", "price_week_mean", "price_d2_mean",
                  "price_d2_min", "price_d2_max", "price_d1_morning"]
MORNING_SLOTS = 16  # D-1 local half-hours ending by 08:00


def model_view(df: pd.DataFrame, target: str = "price") -> tuple[pd.DataFrame, np.ndarray]:
    """The columns a model may see, with the requested target in ``TARGET``, and
    the per-row amount to add to its forecasts to get back to a price."""
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}")
    view = df[VIEW].reset_index(drop=True)
    offset = np.zeros(len(view))
    if target == "spread":
        offset = SPARK_FACTOR * view[GAS].to_numpy(dtype=float)
        view[TARGET] = view[TARGET] - offset
    return view, offset


def local_slot(start_utc: pd.Series) -> pd.Series:
    """Local clock half-hour, 0..47. Clock-change days skip or repeat slots."""
    t = start_utc.dt.tz_convert(LONDON)
    return t.dt.hour * 2 + t.dt.minute // 30


def daily_by_slot(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Days x 48 slots. Repeated autumn slots are averaged; gaps stay NaN."""
    t = pd.DataFrame({"day": pd.to_datetime(df["settlement_date"]),
                      "slot": local_slot(df["start_utc"]), "v": df[column].astype(float)})
    wide = t.pivot_table(index="day", columns="slot", values="v", aggfunc="mean", dropna=False)
    days = pd.date_range(t["day"].min(), t["day"].max())
    return wide.reindex(index=days, columns=range(48))


def shared_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """The ``SHARED`` columns, one row per row of ``df``."""
    out = df[EXOG].astype(float)
    weekday = pd.to_datetime(df["settlement_date"]).dt.day_of_week
    out["is_saturday"] = (weekday == 5).astype(float)
    out["is_sunday"] = (weekday == 6).astype(float)
    return out[SHARED]


def price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Summaries of the target history known at the decision time."""
    day = pd.to_datetime(df["settlement_date"])
    col = local_slot(df["start_utc"]).to_numpy()
    days = pd.date_range(day.min(), day.max())
    row = days.get_indexer(day)
    wide = daily_by_slot(df, TARGET)

    def at_slot(w: pd.DataFrame) -> np.ndarray:
        return w.to_numpy()[row, col]

    def by_day(s: pd.Series) -> np.ndarray:
        return s.reindex(days).to_numpy()[row]

    out = {
        "price_lag2d": at_slot(wide.shift(2)),
        "price_lag7d": at_slot(wide.shift(7)),
        # Same slot, mean of D-8..D-2: the level anchor.
        "price_week_mean": at_slot(wide.shift(2).rolling(7, min_periods=3).mean()),
        "price_d2_mean": by_day(wide.mean(axis=1).shift(2)),
        "price_d2_min": by_day(wide.min(axis=1).shift(2)),
        "price_d2_max": by_day(wide.max(axis=1).shift(2)),
        "price_d1_morning": by_day(wide.iloc[:, :MORNING_SLOTS].mean(axis=1).shift(1)),
    }
    return pd.DataFrame(out, index=df.index)[PRICE_FEATURES]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Price history, shared inputs and the half-hour of the day, per row."""
    out = price_features(df).join(shared_inputs(df))
    out["slot"] = local_slot(df["start_utc"]).astype(float)
    return out
