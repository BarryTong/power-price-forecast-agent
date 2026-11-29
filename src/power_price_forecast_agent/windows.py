"""The fit/forecast windows of the three evaluation schemes, and which windows
each score series and selection rule reads.

=========  =========================================  ==========================
scheme     settings chosen on                         2026 test forecast with
=========  =========================================  ==========================
holdout    Jul-Dec 2025 (fit Jan 2024-Jun 2025)       the same frozen fit
cv         10 time-ordered folds over 2024-2025       one fit on 2024-2025
rolling    monthly forecasts of 2025, expanding fit   monthly refits through 2026
=========  =========================================  ==========================

Every fit stops two days before the first day it forecasts.
"""

from __future__ import annotations

import pandas as pd

from .models import FIT_START, Window

DEV_END = "2025-12-31"
TEST = ("2026-01-01", "2026-10-31")
N_FOLDS = 10


def _day(t: pd.Timestamp) -> str:
    return str(t.date())


def _window(name: str, start: pd.Timestamp, end: pd.Timestamp) -> Window:
    return Window(name, _day(start - pd.Timedelta(days=2)), _day(start), _day(end))


def holdout() -> list[Window]:
    return [_window("holdout", pd.Timestamp("2025-07-01"), pd.Timestamp(TEST[1]))]


def cv_folds() -> list[Window]:
    """Expanding-window folds (as sklearn's TimeSeriesSplit): the days
    2024-01-01..2025-12-31 are cut into 11 blocks, the last 10 being validation
    folds and each fitted on everything before it."""
    days = pd.date_range(FIT_START, DEV_END)
    size = len(days) // (N_FOLDS + 1)
    first = len(days) - N_FOLDS * size
    return [_window(f"cv{k + 1:02d}", days[first + k * size], days[first + (k + 1) * size - 1])
            for k in range(N_FOLDS)]


def static() -> list[Window]:
    return [_window("static", pd.Timestamp(TEST[0]), pd.Timestamp(TEST[1]))]


def rolling() -> list[Window]:
    """One window per month of 2025 and of 2026 to October, each fitted on all
    data before it: every calibration has one more month than the last."""
    months = pd.date_range("2025-01-01", TEST[1], freq="MS")
    return [_window(f"m{m:%Y-%m}", m, m + pd.offsets.MonthEnd(1)) for m in months]


def all_windows() -> list[Window]:
    return holdout() + cv_folds() + static() + rolling()


# series name -> (windows it is made of, first day, last day)
def series() -> dict[str, tuple[list[str], str, str]]:
    folds = cv_folds()
    months = rolling()
    return {
        "holdout_valid": (["holdout"], "2025-07-01", DEV_END),
        "holdout_test": (["holdout"], *TEST),
        "cv": ([w.name for w in folds], folds[0].start, DEV_END),
        "static_test": (["static"], *TEST),
        "rolling_valid": ([w.name for w in months if w.start <= DEV_END], "2025-01-01", DEV_END),
        "rolling_test": ([w.name for w in months if w.start >= TEST[0]], *TEST),
    }


# scheme -> (series used to choose settings, series of the 2026 test)
SCHEMES = {"holdout": ("holdout_valid", "holdout_test"),
           "cv": ("cv", "static_test"),
           "rolling": ("rolling_valid", "rolling_test")}
