"""EVAL_PLAN.md section 3 as code (selection.py) and the gate check that enforces it."""

import numpy as np
import pandas as pd
import pytest

from power_price_forecast_agent import gate, prereg, selection, testlock
from power_price_forecast_agent.metrics import QCOLS, QUANTILES


def candidates(rows: list[tuple]) -> pd.DataFrame:
    t = pd.DataFrame(rows, columns=["model", "target", "config", "pinball", "eliminated"])
    t["half_hours"] = 100
    return t.sort_values(["pinball", "model", "target", "config"], na_position="last").reset_index(drop=True)


def test_primary_is_the_lowest_over_every_model_and_target() -> None:
    chosen = selection.select(candidates([
        ("chronos", "price", "a", 5.0, False), ("lightgbm", "spread", "b", 4.9, False),
        ("seasonal_naive", "spread", "c", 9.0, False), ("seasonal_naive", "price", "d", 8.0, False)]))
    assert chosen["primary"] == {"model": "lightgbm", "target": "spread", "config": "b"}
    assert chosen["runner_up"]["model"] == "chronos"
    assert chosen["benchmark"] == {"model": "seasonal_naive", "target": "price", "config": "d"}
    assert chosen["gap"] == pytest.approx(0.1) and chosen["gap_pct"] == pytest.approx(100 * 0.1 / 4.9)


def test_a_candidate_with_non_finite_forecasts_is_eliminated() -> None:
    chosen = selection.select(candidates([
        ("sarimax", "price", "x", np.nan, True), ("lightgbm", "price", "b", 4.9, False),
        ("chronos", "price", "a", 5.0, False), ("seasonal_naive", "price", "d", 8.0, False)]))
    assert chosen["primary"]["model"] == "lightgbm" and chosen["eliminated"] == 1


def test_an_exact_tie_is_not_broken_silently() -> None:
    with pytest.raises(ValueError, match="tie"):
        selection.select(candidates([("lightgbm", "price", "a", 5.0, False),
                                     ("chronos", "price", "b", 5.0, False),
                                     ("seasonal_naive", "price", "d", 8.0, False)]))


def test_scores_pool_half_hours_and_skip_unpriced_ones(monkeypatch, tmp_path) -> None:
    """Pooled over half-hours (not by month); unpriced half-hours do not count."""
    days = pd.date_range("2025-01-30", "2025-02-02")
    df = pd.DataFrame({"settlement_date": np.repeat(days, 2)})
    df["mid_price_gbp_per_mwh"] = [10.0, np.nan, 10, 10, 10, 10, 10, 10]
    monkeypatch.setattr(prereg, "plan", lambda: {"selection": {"start": "2025-01-30", "end": "2025-02-02"}})
    (tmp_path / "forecasts").mkdir()
    monkeypatch.setattr(selection, "RESULTS", tmp_path)
    monkeypatch.setattr(selection, "MODELS", ["seasonal_naive"])
    monkeypatch.setattr(selection, "selection_windows", lambda: ["all"])
    q = np.tile(np.full(len(QUANTILES), 10.0), (8, 1))
    q[0] += 2.0  # only a priced row moves the score
    q[1] += 50.0  # unpriced: ignored
    for target in ("price", "spread"):
        f = pd.DataFrame(q, columns=QCOLS).assign(window="all", config="c", row=np.arange(8))
        f.to_parquet(tmp_path / "forecasts" / f"seasonal_naive__{target}.parquet")
    out = selection.scores(df)
    want = float(np.mean([(1 - lv) * 2.0 for lv in QUANTILES]) / 7)  # 7 priced half-hours
    assert out["pinball"].tolist() == pytest.approx([want, want])
    assert (out["half_hours"] == 7).all()


def test_gate_fails_when_the_plan_disagrees_with_the_rule() -> None:
    chosen = {"primary": {"model": "lightgbm", "target": "spread", "config": "a"},
              "benchmark": {"model": "seasonal_naive", "target": "spread", "config": "n"},
              "runner_up": {"model": "chronos", "target": "price", "config": "b"},
              "gap": 0.01, "gap_pct": 0.2}
    agree = {"primary": dict(chosen["primary"]), "benchmark": dict(chosen["benchmark"])}
    assert gate.check_selection(chosen, agree)["passed"]
    hand = {"primary": {**chosen["primary"], "config": "typed by hand"}, "benchmark": agree["benchmark"]}
    check = gate.check_selection(chosen, hand)
    assert not check["passed"] and "typed by hand" in check["detail"]
    bench = {"primary": agree["primary"], "benchmark": {**agree["benchmark"], "target": "price"}}
    assert not gate.check_selection(chosen, bench)["passed"]


@pytest.mark.skipif(not (testlock.DEV_TABLE.exists() and (selection.RESULTS / "forecasts").exists()),
                    reason="needs the modelling table and the stored forecasts")
def test_rule_on_the_stored_forecasts_gives_the_plans_primary_and_benchmark() -> None:
    table = selection.scores()
    assert len(table) == 102 and not table["eliminated"].any()
    assert (table["half_hours"] == table["half_hours"].iloc[0]).all()  # same half-hours for all
    chosen = selection.select(table)
    assert selection.disagreements(chosen) == []


@pytest.mark.skipif(not (testlock.DEV_TABLE.exists() and (selection.RESULTS / "forecasts").exists()),
                    reason="needs the modelling table and the stored forecasts")
def test_mcp_flag_follows_the_primary_the_gate_computes(tmp_path, monkeypatch) -> None:
    """The gate writes selection.select() into its report; the MCP server's
    is_registered_primary reads it from there."""
    import json

    import anyio
    from mcp import Client

    from power_price_forecast_agent import mcp_server

    chosen = selection.select()
    path = tmp_path / "gate_report.json"
    path.write_text(json.dumps({"passed": False, "checks": [], "selection": chosen}))
    monkeypatch.setattr(mcp_server, "GATE_REPORT", path)
    mcp_server.forecast.cache_clear()
    p = chosen["primary"]
    model = {v: k for k, v in mcp_server.MODELS.items()}[p["model"]]

    async def go():
        async with Client(mcp_server.create_server()) as client:
            return await client.call_tool("forecast_price", {"delivery_date": "2026-03-30",
                                                             "model": model, "target": p["target"]})
    out = anyio.run(go).structured_content
    mcp_server.forecast.cache_clear()
    assert out["registered_primary"] == f"{p['model']}/{p['target']}/rolling/{p['config']}"
    assert out["is_registered_primary"] == (out["config"] == p["config"])
