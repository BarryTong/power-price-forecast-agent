"""The only door to the modelling data.

``load_table()`` returns development rows only. Test data needs all of: the
``unlock_test=True`` argument, ``EVAL_UNLOCK_TEST=1`` in the environment (set by
the person running the final evaluation, never by an agent), a written reason
and a frozen EVAL_PLAN.md. Every request, granted or refused, is appended to
``docs/test_access_log.jsonl``.

This stops accidents and leaves a trace. It is not a security boundary: code
with access to the file system can bypass it.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime, timezone

import pandas as pd

from . import prereg

ENV = "EVAL_UNLOCK_TEST"
DEV_TABLE = prereg.ROOT / "data" / "processed" / "model_2024-01_2026-10.parquet"
TEST_TABLE = prereg.ROOT / "data" / "locked" / "test_table.parquet"


class TestDataLocked(PermissionError):
    __test__ = False  # not a pytest class


def development_end() -> date:
    return date.fromisoformat(prereg.plan()["development"]["end"])


def authorise(reason: str | None) -> None:
    """Log a request for data beyond the development period; raise unless allowed."""
    refusal = None
    if os.environ.get(ENV) != "1":
        refusal = f"{ENV}=1 is not set"
    elif not (reason or "").strip():
        refusal = "no reason given"
    else:
        refusal = prereg.frozen_problem()
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "granted": refusal is None, "reason": reason, "refusal": refusal,
             "argv": sys.argv}
    prereg.ACCESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with prereg.ACCESS_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    if refusal:
        raise TestDataLocked(f"test data is locked: {refusal}")


def load_table(*, unlock_test: bool = False, reason: str | None = None) -> pd.DataFrame:
    """The half-hourly modelling table, ``settlement_date`` as datetime."""
    if unlock_test:
        authorise(reason)
    df = pd.read_parquet(DEV_TABLE)
    df["settlement_date"] = pd.to_datetime(df["settlement_date"])
    df = df[df["settlement_date"] <= pd.Timestamp(development_end())]
    if unlock_test:
        extra = pd.read_parquet(TEST_TABLE)
        extra["settlement_date"] = pd.to_datetime(extra["settlement_date"])
        df = pd.concat([df, extra[extra["settlement_date"] > df["settlement_date"].max()]])
    return df.reset_index(drop=True)


def load_history(name: str) -> pd.DataFrame:
    """One downloaded source (``history.PULLS``), with every row that describes a
    date after the development period dropped. For audit tools that need
    publication stamps the modelling table does not keep; models use
    ``load_table``. There is no unlock: test-period raw data never passes here."""
    from . import history  # history imports this module

    if name not in history.PULLS:
        raise ValueError(f"unknown source {name!r}")
    path = history.HIST / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run power_price_forecast_agent.history")
    return history.trim(name, pd.read_parquet(path), development_end())
