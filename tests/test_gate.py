"""The test-data lock, the gate's checks and the guard on results.md."""

import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from power_price_forecast_agent import build_week, gate, history, prereg, testlock


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    """A small table, a private access log and a plan treated as frozen."""
    dev, locked = tmp_path / "dev.parquet", tmp_path / "test.parquet"
    pd.DataFrame({"settlement_date": ["2026-10-31", "2026-11-01"], "v": [1, 2]}).to_parquet(dev)
    pd.DataFrame({"settlement_date": ["2026-12-01"], "v": [3]}).to_parquet(locked)
    monkeypatch.setattr(testlock, "DEV_TABLE", dev)
    monkeypatch.setattr(testlock, "TEST_TABLE", locked)
    monkeypatch.setattr(prereg, "ACCESS_LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(prereg, "frozen_problem", lambda: None)
    monkeypatch.delenv(testlock.ENV, raising=False)
    return tmp_path


def log(path) -> list[dict]:
    return [json.loads(x) for x in (path / "log.jsonl").read_text().splitlines()]


def test_default_load_is_development_rows_only(sandbox) -> None:
    assert testlock.load_table()["v"].tolist() == [1]
    assert not (sandbox / "log.jsonl").exists()


@pytest.mark.parametrize("env, reason", [(None, "final run"), ("1", None), ("1", "  ")])
def test_unlock_needs_switch_and_reason_and_refusals_are_logged(sandbox, monkeypatch,
                                                                env, reason) -> None:
    if env:
        monkeypatch.setenv(testlock.ENV, env)
    with pytest.raises(testlock.TestDataLocked):
        testlock.load_table(unlock_test=True, reason=reason)
    assert [e["granted"] for e in log(sandbox)] == [False]


def test_unlock_is_refused_while_the_plan_is_not_frozen(sandbox, monkeypatch) -> None:
    monkeypatch.setenv(testlock.ENV, "1")
    monkeypatch.setattr(prereg, "frozen_problem", lambda: "uncommitted")
    with pytest.raises(testlock.TestDataLocked, match="uncommitted"):
        testlock.load_table(unlock_test=True, reason="final run")


def test_every_granted_read_is_logged(sandbox, monkeypatch) -> None:
    monkeypatch.setenv(testlock.ENV, "1")
    for _ in range(2):
        assert testlock.load_table(unlock_test=True, reason="final run")["v"].tolist() == [1, 3]
    assert [(e["granted"], e["reason"]) for e in log(sandbox)] == [(True, "final run")] * 2


@pytest.mark.parametrize("name, column", [("ocnmfd", "forecastDate"), ("sap", "gas_day"),
                                          ("demand_forecast_da", "Date")])
def test_load_history_drops_rows_after_the_development_period(sandbox, monkeypatch,
                                                              name, column) -> None:
    hist = sandbox / "history"
    hist.mkdir()
    monkeypatch.setattr(history, "HIST", hist)
    pd.DataFrame({column: ["2026-10-30", "2026-10-31", "2026-11-01", "2026-12-05"]}) \
        .to_parquet(hist / f"{name}.parquet")
    assert testlock.load_history(name)[column].tolist() == ["2026-10-30", "2026-10-31"]
    assert not (sandbox / "log.jsonl").exists()  # development reads are not test access


def test_load_history_has_no_unlock(sandbox, monkeypatch) -> None:
    """Even with the unlock switched on, raw rows after the development period never pass."""
    hist = sandbox / "history"
    hist.mkdir()
    monkeypatch.setattr(history, "HIST", hist)
    monkeypatch.setenv(testlock.ENV, "1")
    pd.DataFrame({"gas_day": ["2026-10-31", "2026-12-05"]}).to_parquet(hist / "sap.parquet")
    assert testlock.load_history("sap")["gas_day"].tolist() == ["2026-10-31"]


def test_load_history_refuses_unknown_or_missing_sources(sandbox, monkeypatch) -> None:
    monkeypatch.setattr(history, "HIST", sandbox / "nothing")
    with pytest.raises(ValueError, match="unknown source"):
        testlock.load_history("locked_test_table")
    with pytest.raises(FileNotFoundError, match="history"):
        testlock.load_history("sap")


def test_plan_matches_the_periods_it_describes() -> None:
    plan = prereg.plan()
    assert plan["development"]["end"] < plan["test"]["start"]
    assert plan["selection"]["end"] <= plan["development"]["end"]


def test_crossing_or_missing_quantiles_are_caught() -> None:
    good = np.array([[1.0, 2.0, 3.0]])
    assert gate.quantile_problem(good, 1e-4) is None
    assert "crossing" in gate.quantile_problem(np.array([[1.0, 3.0, 2.0]]), 1e-4)
    assert "non-finite" in gate.quantile_problem(np.array([[1.0, np.nan, 2.0]]), 1e-4)


def test_bootstrap_passes_only_a_clear_improvement() -> None:
    settings = prereg.plan()["gate"]
    rng = np.random.default_rng(1)
    y = rng.normal(80, 10, 48 * 200)
    days = np.repeat(np.arange(200), 48)
    levels = np.linspace(-15, 15, 10)
    good = y[:, None] + levels / 5
    bad = y[:, None] + rng.normal(0, 20, len(y))[:, None] + levels

    def passes(a, b):
        return gate.check_bootstrap(gate.bootstrap_difference(y, a, b, days, settings))["passed"]

    assert passes(good, bad)
    assert not passes(bad, good)
    assert not passes(good, good)  # no difference is not an improvement


@pytest.mark.parametrize("report, message", [
    (None, "not been run"),
    ({"passed": False, "checks": [{"check": "x", "passed": False}], "fingerprint": "a"}, "failed"),
    ({"passed": True, "checks": [{"check": "x", "passed": True}], "fingerprint": "old"}, "changed"),
])
def test_results_are_refused_without_a_current_passing_gate(monkeypatch, tmp_path,
                                                            report, message) -> None:
    path = tmp_path / "gate_report.json"
    if report:
        path.write_text(json.dumps(report))
    monkeypatch.setattr(gate, "REPORT", path)
    monkeypatch.setattr(gate, "fingerprint", lambda: "new")
    monkeypatch.setattr(prereg, "frozen_problem", lambda: None)
    with pytest.raises(RuntimeError, match=message):
        gate.require_pass()


@pytest.mark.parametrize("name, column", sorted(history.DATE_COLUMNS.items()))
def test_downloads_drop_rows_after_the_cutoff(name, column) -> None:
    df = pd.DataFrame({column: ["2026-10-31", "2026-11-01", "2026-12-05"]})
    assert history.trim(name, df, date(2026, 10, 31))[column].tolist() == ["2026-10-31"]


def test_cached_history_holds_nothing_after_the_cutoff() -> None:
    files = list(history.HIST.glob("*.parquet"))
    if not files:
        pytest.skip("no downloads yet")
    for path in files:
        df = pd.read_parquet(path)
        assert len(history.trim(path.stem, df, history.END)) == len(df), path.name
    assert not list(history.HIST.rglob("*.csv")), "raw files are not trimmed"


def test_week_build_past_the_development_period_is_locked(sandbox) -> None:
    with pytest.raises(testlock.TestDataLocked):
        build_week.build(date(2026, 12, 1))


STAMP = prereg.ROOT / "docs" / "results.gate.json"


@pytest.mark.skipif(not STAMP.exists(), reason="no gated report yet")
def test_results_md_is_what_the_gated_writer_produced() -> None:
    text = (prereg.ROOT / "docs" / "results.md").read_bytes()
    assert hashlib.sha256(text).hexdigest() == json.loads(STAMP.read_text())["sha256"], \
        "docs/results.md was edited outside power_price_forecast_agent.report"
