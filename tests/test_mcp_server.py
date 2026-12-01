"""The MCP server, exercised through an in-memory MCP client (``mcp.Client`` on the
server object): every call goes through the tool schema, argument validation and
result serialisation, as it would for an agent."""

import json
from datetime import date, timedelta

import anyio
import numpy as np
import pandas as pd
import pytest
from mcp import Client

from power_price_forecast_agent import mcp_server as s
from power_price_forecast_agent import prereg, testlock
from power_price_forecast_agent.metrics import QCOLS
from power_price_forecast_agent.timeutils import decision_time_utc, periods_in_day

pytestmark = pytest.mark.skipif(
    not (testlock.DEV_TABLE.exists() and (s.RESULTS / "metrics.csv").exists()),
    reason="needs the modelling table and the experiment's results")

QF = [f"{c}_gbp_per_mwh" for c in QCOLS]
NORMAL, SPRING, AUTUMN = "2026-03-30", "2026-03-29", "2026-10-25"
MODELS = ["seasonal_naive", "lightgbm", "sarimax", "chronos2"]


def call(name: str, args: dict):
    async def go():
        async with Client(s.create_server()) as client:
            return await client.call_tool(name, args)
    return anyio.run(go)


def ok(name: str, args: dict) -> dict:
    result = call(name, args)
    assert not result.is_error, result.content[0].text
    return result.structured_content


def error(name: str, args: dict) -> str:
    result = call(name, args)
    assert result.is_error
    text = result.content[0].text
    assert "Traceback" not in text and 'File "' not in text
    return text


@pytest.fixture
def access_log(tmp_path, monkeypatch):
    log = tmp_path / "test_access_log.jsonl"
    monkeypatch.setattr(prereg, "ACCESS_LOG", log)
    return log


# ---------------------------------------------------------------------- schema
def test_tools_are_listed_with_their_input_schemas() -> None:
    async def go():
        async with Client(s.create_server()) as client:
            return {t.name: t for t in (await client.list_tools()).tools}
    tools = anyio.run(go)
    assert set(tools) == {"forecast_price", "explain_inputs", "optimise_battery"}

    f = tools["forecast_price"].input_schema
    assert f["required"] == ["delivery_date"]
    assert f["properties"]["delivery_date"]["format"] == "date"
    # No default setting: left out, model, target and scheme are the gate's registered primary.
    for field, values in [("model", MODELS), ("target", ["price", "spread"]),
                          ("scheme", ["holdout", "cv", "rolling"])]:
        prop = f["properties"][field]
        assert prop["anyOf"] == [{"enum": values, "type": "string"}, {"type": "null"}]
        assert prop["default"] is None

    assert tools["explain_inputs"].input_schema["required"] == ["delivery_date"]
    assert list(tools["explain_inputs"].input_schema["properties"]) == ["delivery_date"]

    b = tools["optimise_battery"].input_schema["properties"]
    assert set(b) == {"delivery_date", "prices", "model", "target", "scheme", "power_mw",
                      "energy_mwh", "efficiency_each_way", "max_cycles_per_day", "initial_soc_frac"}
    assert {"enum": ["forecast", "actual"], "type": "string"} in b["prices"]["anyOf"]
    assert {"items": {"type": "number"}, "type": "array"} in b["prices"]["anyOf"]
    assert (b["power_mw"]["exclusiveMinimum"], b["power_mw"]["default"]) == (0, 50.0)
    assert (b["energy_mwh"]["exclusiveMinimum"], b["energy_mwh"]["default"]) == (0, 100.0)
    assert (b["efficiency_each_way"]["exclusiveMinimum"], b["efficiency_each_way"]["maximum"],
            b["efficiency_each_way"]["default"]) == (0, 1, 0.95)
    assert (b["max_cycles_per_day"]["exclusiveMinimum"], b["max_cycles_per_day"]["default"]) == (0, 1.0)
    assert (b["initial_soc_frac"]["minimum"], b["initial_soc_frac"]["maximum"],
            b["initial_soc_frac"]["default"]) == (0, 1, 0.5)


# -------------------------------------------------------------- forecast_price
@pytest.mark.parametrize("day, n", [(NORMAL, 48), (SPRING, 46), (AUTUMN, 50), ("2025-10-26", 50)])
@pytest.mark.parametrize("model", MODELS)
def test_forecast_has_one_row_per_settlement_period(day, n, model) -> None:
    out = ok("forecast_price", {"delivery_date": day, "model": model})
    rows = out["rows"]
    assert len(rows) == n == periods_in_day(date.fromisoformat(day))
    assert [r["settlement_period"] for r in rows] == list(range(1, n + 1))
    starts = pd.to_datetime([r["start_utc"] for r in rows])
    assert str(starts.tz) == "UTC" and (starts[1:] - starts[:-1] == pd.Timedelta(minutes=30)).all()
    assert starts[0] == pd.Timestamp(day, tz="Europe/London").tz_convert("UTC")
    q = np.array([[r[c] for c in QF] for r in rows], dtype=float)
    assert np.isfinite(q).all()
    assert (np.diff(q, axis=1) >= 0).all()  # non-decreasing in every row
    assert out["decision_time_utc"] == pd.Timestamp(decision_time_utc(date.fromisoformat(day))).isoformat()
    assert out["data_period"] == "development" and out["gate_passed"] is False


@pytest.mark.parametrize("scheme", ["holdout", "cv", "rolling"])
@pytest.mark.parametrize("target", ["price", "spread"])
@pytest.mark.parametrize("model", MODELS)
def test_forecast_is_the_stored_backtest_forecast_bit_for_bit(model, target, scheme) -> None:
    """The experiment's saved predictions (scored periods of 2026, chosen setting)."""
    stored = s.MODELS[model]
    p = pd.read_parquet(s.RESULTS / "predictions" / f"{stored}__{target}__{scheme}.parquet")
    for day in [SPRING, NORMAL, AUTUMN, "2026-07-27"]:  # 2026-07-27 has unpriced periods
        out = ok("forecast_price", {"delivery_date": day, "model": model,
                                    "target": target, "scheme": scheme})
        mine = pd.DataFrame(out["rows"]).set_index(pd.to_datetime([r["start_utc"] for r in out["rows"]]))
        theirs = p[p["settlement_date"] == pd.Timestamp(day)].set_index("start_utc")
        assert len(theirs) > 0
        np.testing.assert_array_equal(mine.loc[theirs.index, QF].to_numpy(dtype=float),
                                      theirs[QCOLS].to_numpy())
        metrics = pd.read_csv(s.RESULTS / "metrics.csv").query(
            "model == @stored and target == @target and scheme == @scheme and part == 'test'")
        assert out["config"] == metrics["config"].item()


def test_spread_forecast_is_converted_back_with_the_known_gas_term() -> None:
    """Stored spread forecasts already add 2.0 x known gas back: they are power prices,
    near the price-target forecast rather than about 2 x gas below it."""
    day = NORMAL
    price = ok("forecast_price", {"delivery_date": day, "model": "lightgbm", "target": "price"})
    spread = ok("forecast_price", {"delivery_date": day, "model": "lightgbm", "target": "spread"})
    med = lambda o: np.array([r["q50_gbp_per_mwh"] for r in o["rows"]])
    gas = s.table().loc[s.rows_by_day()[date.fromisoformat(day)], "known_gas_sap_gbp_per_mwh_th"].iloc[0]
    assert abs((med(spread) - med(price)).mean()) < 0.5 * 2.0 * gas


def test_repeated_calls_give_the_same_output() -> None:
    args = {"delivery_date": NORMAL, "model": "sarimax", "target": "spread", "scheme": "cv"}
    first = ok("forecast_price", args)
    s.forecast.cache_clear()
    assert ok("forecast_price", args) == first
    battery = {"delivery_date": NORMAL, "prices": "forecast", "model": "lightgbm"}
    assert ok("optimise_battery", battery) == ok("optimise_battery", battery)


@pytest.fixture
def gate_file(tmp_path, monkeypatch):
    """Point the server at a gate report holding ``selection`` (or none)."""
    def write(selection: dict | None):
        report = {"passed": False, "checks": []}
        if selection is not None:
            report["selection"] = selection
        path = tmp_path / "gate_report.json"
        path.write_text(json.dumps(report))
        monkeypatch.setattr(s, "GATE_REPORT", path)
        s.forecast.cache_clear()
    yield write
    s.forecast.cache_clear()


def test_registered_primary_is_the_gates_computed_primary(gate_file) -> None:
    """Not the plan's hand-entered JSON: change the gate's computed primary and the flag follows."""
    gate_file({"primary": {"model": "chronos", "target": "price", "config": "context_days=170"}})
    hit = ok("forecast_price", {"delivery_date": NORMAL, "model": "chronos2", "target": "price"})
    assert hit["is_registered_primary"] is True
    assert hit["registered_primary"] == "chronos/price/rolling/context_days=170"
    for other in [{"model": "chronos2", "target": "spread"}, {"model": "lightgbm", "target": "price"},
                  {"model": "chronos2", "target": "price", "scheme": "cv"}]:
        assert ok("forecast_price", {"delivery_date": NORMAL, **other})["is_registered_primary"] is False


    default = ok("forecast_price", {"delivery_date": NORMAL})
    assert (default["model"], default["config"], default["is_registered_primary"]) == \
        ("chronos2", "context_days=170", True)


def test_without_a_computed_primary_nothing_is_flagged(gate_file) -> None:
    gate_file(None)
    out = ok("forecast_price", {"delivery_date": NORMAL, "model": "lightgbm", "target": "spread",
                                "scheme": "rolling"})
    assert out["is_registered_primary"] is False and out["registered_primary"].startswith("unknown")
    assert out["analysis"] == "secondary"


FAKE_CHRONOS = {"primary": {"model": "chronos", "target": "price", "config": "context_days=170"}}
EXPLICIT = {"model": "lightgbm", "target": "spread", "scheme": "rolling"}


def test_analysis_is_registered_primary_exactly_when_flagged(gate_file) -> None:
    """Each call's expected flag is stated, including an explicit request that resolves to
    exactly the (fake) primary's setting and so is the primary."""
    real = s.gate_report()["selection"]
    cases = [
        (real, {}, True),
        (real, {"target": "spread"}, False),
        (real, EXPLICIT, False),
        (real, {"model": "chronos2", "target": "price", "scheme": "rolling"}, False),
        (FAKE_CHRONOS, {}, True),
        (FAKE_CHRONOS, {"model": "chronos2", "target": "price", "scheme": "rolling"}, True),
        (FAKE_CHRONOS, {"model": "chronos2", "target": "price"}, True),
        (FAKE_CHRONOS, {"target": "price"}, True),
        (FAKE_CHRONOS, {"scheme": "cv"}, False),
        (FAKE_CHRONOS, {"target": "spread"}, False),
        (FAKE_CHRONOS, EXPLICIT, False),
    ]
    for selection, args, expected in cases:
        gate_file(selection)
        out = ok("forecast_price", {"delivery_date": NORMAL, **args})
        assert out["is_registered_primary"] is expected, (selection, args)
        assert out["analysis"] == ("registered_primary" if expected else "secondary"), (selection, args)
        battery = ok("optimise_battery", {"delivery_date": NORMAL, "prices": "forecast", **args})
        assert battery["analysis"] == out["analysis"], (selection, args)


def test_gate_fields_are_read_per_call_not_cached(gate_file) -> None:
    """A cached forecast (a real cache hit) still reports the gate report as it is now."""
    args = {"delivery_date": NORMAL, "model": "sarimax", "target": "spread", "scheme": "rolling"}
    gate_file(FAKE_CHRONOS)
    before = ok("forecast_price", args)
    report = {"passed": True, "checks": [],
              "selection": {"primary": {"model": "lightgbm", "target": "price", "config": "x=1"}}}
    s.GATE_REPORT.write_text(json.dumps(report))  # no cache_clear
    hits = s.forecast.cache_info().hits
    after = ok("forecast_price", args)
    assert s.forecast.cache_info().hits == hits + 1  # served from the cache
    assert before["registered_primary"].startswith("chronos/") and before["gate_passed"] is False
    assert after["registered_primary"] == "lightgbm/price/rolling/x=1" and after["gate_passed"] is True
    assert after["rows"] == before["rows"]


def test_a_returned_forecast_cannot_change_the_cache(gate_file) -> None:
    gate_file(s.gate_report()["selection"])
    setting = s.resolve(None, None, None)
    first = s.forecast_response(date.fromisoformat(NORMAL), setting)
    want = first.rows[0].q50_gbp_per_mwh
    first.rows[0].q50_gbp_per_mwh = -999.0
    first.rows.append(first.rows[0])
    second = s.forecast_response(date.fromisoformat(NORMAL), setting)
    assert s.forecast.cache_info().hits >= 1
    assert second.rows[0].q50_gbp_per_mwh == want != -999.0
    assert len(second.rows) == periods_in_day(date.fromisoformat(NORMAL))
    assert second.rows is not first.rows and second.rows[0] is not first.rows[0]


@pytest.mark.parametrize("passed, expected", [(True, True), ("false", False), ("true", False),
                                              (1, False), (None, False), ("missing", False)])
def test_gate_passed_only_for_the_boolean_true(gate_file, passed, expected) -> None:
    gate_file(s.gate_report()["selection"])
    report = json.loads(s.GATE_REPORT.read_text())
    report.pop("passed")
    if passed != "missing":
        report["passed"] = passed
    s.GATE_REPORT.write_text(json.dumps(report))
    assert ok("forecast_price", {"delivery_date": NORMAL})["gate_passed"] is expected
    assert ok("optimise_battery", {"delivery_date": NORMAL, "prices": "actual"})["gate_passed"] is expected


UNSERVABLE = {
    "unknown model": {"selection": {"primary": {"model": "xgboost", "target": "price", "config": "a=1"}}},
    "no target": {"selection": {"primary": {"model": "lightgbm", "config": "a=1"}}},
    "no config": {"selection": {"primary": {"model": "lightgbm", "target": "spread"}}},
    "list model": {"selection": {"primary": {"model": ["lightgbm"], "target": "spread", "config": "a=1"}}},
    "list scheme": {"selection": {"scheme": ["monthly_rolling"], **FAKE_CHRONOS}},
    "unknown scheme": {"selection": {"scheme": "weekly", **FAKE_CHRONOS}},
    "primary not an object": {"selection": {"primary": ["lightgbm"]}},
    "selection a list": {"selection": [1]},
    "selection a string": {"selection": "lightgbm"},
    "report a list": [1, 2],
}


@pytest.mark.parametrize("name", list(UNSERVABLE))
def test_an_unservable_primary_is_refused_but_explicit_requests_still_work(gate_file, name) -> None:
    gate_file(None)
    report = UNSERVABLE[name]
    if isinstance(report, dict):
        report = {"passed": False, "checks": [], **report}
    s.GATE_REPORT.write_text(json.dumps(report))
    for tool, args in [("forecast_price", {}), ("forecast_price", {"target": "spread"}),
                       ("optimise_battery", {"prices": "forecast"})]:
        text = error(tool, {"delivery_date": NORMAL, **args})
        assert "is not one this server can serve" in text, (name, tool, args, text)
        assert "Error:" not in text and "failed:" not in text, text
    out = ok("forecast_price", {"delivery_date": NORMAL, **EXPLICIT})
    assert out["analysis"] == "secondary" and out["is_registered_primary"] is False
    assert out["registered_primary"].startswith("unservable")
    assert ok("optimise_battery", {"delivery_date": NORMAL, "prices": "forecast", **EXPLICIT})["analysis"] \
        == "secondary"


def test_a_primary_config_with_no_stored_forecast_is_refused_clearly(gate_file) -> None:
    gate_file({"primary": {"model": "lightgbm", "target": "spread", "config": "nope=1"}})
    for tool, args in [("forecast_price", {}), ("optimise_battery", {"prices": "forecast"})]:
        text = error(tool, {"delivery_date": NORMAL, **args})
        assert "the gate's computed primary lightgbm/spread/rolling/nope=1 has no stored forecast" in text
        assert "no other setting is substituted" in text
    out = ok("forecast_price", {"delivery_date": NORMAL, **EXPLICIT})
    assert out["analysis"] == "secondary" and out["config"] != "nope=1"


def test_no_primary_refuses_instead_of_falling_back(gate_file) -> None:
    """Without a computed primary there is nothing to serve by default and nothing to fill
    a partial request from: a refusal, never another model."""
    gate_file(None)
    for tool, args in [("forecast_price", {}), ("forecast_price", {"target": "spread"}),
                       ("optimise_battery", {"prices": "forecast"})]:
        text = error(tool, {"delivery_date": NORMAL, **args})
        assert "eval gate has not recorded a computed primary" in text, (tool, args)


@pytest.mark.parametrize("day", [SPRING, NORMAL, AUTUMN])
def test_no_arguments_serve_the_stored_primary_bit_for_bit(day) -> None:
    """The default is the primary the gate computed, and its numbers are exactly the
    stored forecasts the gate scores (gate.stored)."""
    from power_price_forecast_agent import gate

    primary = s.gate_primary()
    assert primary is not None
    out = ok("forecast_price", {"delivery_date": day})
    assert out["is_registered_primary"] is True and out["analysis"] == "registered_primary"
    assert (s.MODELS[out["model"]], out["target"], out["config"]) == \
        (primary["model"], primary["target"], primary["config"])
    assert out["scheme"] == s.SCHEME_OF_PLAN[s.gate_report()["selection"]["scheme"]]
    assert out["registered_primary"] == \
        f"{primary['model']}/{primary['target']}/{out['scheme']}/{primary['config']}"

    df = s.table()
    selection_rows = gate.selection_rows(df)
    day_rows = s.rows_by_day()[date.fromisoformat(day)]
    stored = gate.stored(df, primary)[np.searchsorted(selection_rows, day_rows)]
    assert np.array_equal(selection_rows[np.searchsorted(selection_rows, day_rows)], day_rows)
    mine = np.array([[r[c] for c in QF] for r in out["rows"]], dtype=float)
    np.testing.assert_array_equal(mine, stored)

    battery = ok("optimise_battery", {"delivery_date": day, "prices": "forecast"})
    assert battery["analysis"] == "registered_primary"
    assert battery["prices"] == f"forecast:{out['model']}/{out['target']}/{out['scheme']}/{out['config']}"
    assert [p["price_used_gbp_per_mwh"] for p in battery["per_period"]] == \
        [r["q50_gbp_per_mwh"] for r in out["rows"]]


def test_explicit_request_is_secondary() -> None:
    """Even the primary's own model, target and scheme, named explicitly, serve the
    experiment's per-scheme setting, which is not the primary."""
    primary = s.gate_primary()
    out = ok("forecast_price", {"delivery_date": NORMAL, "model": "lightgbm", "target": "spread",
                                "scheme": "rolling"})
    assert out["is_registered_primary"] is False and out["analysis"] == "secondary"
    assert out["config"] == s.chosen_configs()["lightgbm", "spread", "rolling"] != primary["config"]
    battery = ok("optimise_battery", {"delivery_date": NORMAL, "prices": "forecast", "model": "sarimax"})
    assert battery["analysis"] == "secondary"
    assert ok("optimise_battery", {"delivery_date": NORMAL, "prices": "actual"})["analysis"] is None


def test_partial_arguments_are_filled_from_the_primary() -> None:
    """target='spread' alone: the primary's model and scheme, the per-scheme config, secondary."""
    primary = s.gate_primary()
    out = ok("forecast_price", {"delivery_date": NORMAL, "target": "spread"})
    assert (s.MODELS[out["model"]], out["target"], out["scheme"]) == \
        (primary["model"], "spread", s.PRIMARY_SCHEME) == ("lightgbm", "spread", "rolling")
    assert out["config"] == s.chosen_configs()["lightgbm", "spread", "rolling"]
    assert out["analysis"] == "secondary" and out["is_registered_primary"] is False


def test_day_used_to_choose_the_setting_is_flagged() -> None:
    secondary = {"model": "chronos2", "target": "price", "scheme": "rolling"}
    assert ok("forecast_price", {"delivery_date": "2025-05-01", **secondary})["day_used_to_choose_setting"]
    assert ok("forecast_price", {"delivery_date": NORMAL, **secondary})["day_used_to_choose_setting"] is False
    # The primary was chosen on EVAL_PLAN.md's selection period, which holds NORMAL too.
    assert ok("forecast_price", {"delivery_date": NORMAL})["day_used_to_choose_setting"] is True


def test_a_date_outside_the_scheme_is_refused() -> None:
    text = error("forecast_price", {"delivery_date": "2024-06-01", "scheme": "rolling"})
    assert "no stored 'rolling' forecast" in text and "2025-01-01 to 2026-10-31" in text


def test_bad_arguments_get_a_readable_message() -> None:
    assert "model" in error("forecast_price", {"delivery_date": NORMAL, "model": "gpt"})
    assert "delivery_date" in error("forecast_price", {"delivery_date": "30/03/2026"})


# --------------------------------------------------------------------- the lock
@pytest.mark.parametrize("tool", ["forecast_price", "explain_inputs", "optimise_battery"])
def test_a_locked_window_date_is_refused_and_logged(tool, access_log, monkeypatch) -> None:
    monkeypatch.setenv(testlock.ENV, "1")  # even with the unlock set, the server refuses
    text = error(tool, {"delivery_date": "2027-01-05"})
    assert "delivery_date 2027-01-05 is in the locked holdout window 2026-12-01 to 2027-03-31 " \
           "(EVAL_PLAN.md)" in text
    entries = [json.loads(line) for line in access_log.read_text().splitlines()]
    assert len(entries) == 1
    assert entries[0]["granted"] is False
    assert entries[0]["reason"] == f"mcp_server {tool}: delivery_date 2027-01-05"


def test_buffer_dates_are_refused_and_logged(access_log) -> None:
    assert "unscored buffer" in error("forecast_price", {"delivery_date": "2026-11-15"})
    assert json.loads(access_log.read_text())["granted"] is False


def test_the_server_reads_no_row_after_the_development_period(monkeypatch) -> None:
    """Everything it reads comes through testlock; nothing it holds is later."""
    end = pd.Timestamp(testlock.development_end())
    ok("explain_inputs", {"delivery_date": "2026-10-31"})
    assert s.table()["settlement_date"].max() <= end
    for name in ["demand_forecast_da", "embedded", "windfor", "ocnmfd", "ocnmfd2"]:
        assert pd.to_datetime(s.history(name)["settlement_date"]).max() <= end
    assert pd.to_datetime(s.history("sap")["gas_day"]).max() <= end


# --------------------------------------------------------------- explain_inputs
@pytest.mark.parametrize("day", [NORMAL, SPRING, AUTUMN, "2024-10-27", "2025-07-15", "2026-06-30"])
def test_every_vintage_was_published_by_the_decision_time(day) -> None:
    out = ok("explain_inputs", {"delivery_date": day})
    decision = pd.Timestamp(out["decision_time_utc"])
    assert decision == pd.Timestamp(decision_time_utc(date.fromisoformat(day)))
    from power_price_forecast_agent.features import EXOG
    assert [i["column"] for i in out["inputs"]] == EXOG
    for i in out["inputs"]:
        for k in ("publish_time_utc_first", "publish_time_utc_last"):
            if i[k] is not None:
                assert pd.Timestamp(i[k]) <= decision, (i["column"], i[k])
        assert i["latest_vintage_at_or_before_decision"] in (True, None), i["column"]
        assert i["periods"] == periods_in_day(date.fromisoformat(day))
    stamped = {i["column"] for i in out["inputs"] if i["publish_time_utc_last"] is not None}
    assert stamped == set(EXOG) - {"fc_temp_c", "fc_wind100m_ms", "fc_ghi_wm2", "is_holiday"}
    gas = out["known_gas"]
    assert gas["matches_table"] and pd.Timestamp(gas["published_utc"]) <= decision
    assert date.fromisoformat(gas["gas_day"]) <= date.fromisoformat(day) - timedelta(days=3)
    history_end = pd.Timestamp(out["history_ends_before_utc"])
    assert pd.Timestamp(out["last_history_period"]["start_utc"]) < history_end <= decision
    assert pd.Timestamp(out["last_priced_period"]["start_utc"]) < history_end


# ------------------------------------------------------------- optimise_battery
@pytest.mark.parametrize("day", [NORMAL, SPRING, AUTUMN, "2026-07-27"])
def test_actual_prices_reproduce_the_backtest_perfect_foresight_revenue(day) -> None:
    out = ok("optimise_battery", {"delivery_date": day, "prices": "actual"})
    b = pd.read_csv(s.RESULTS / "battery_daily.csv")
    want = b.query("strategy == 'perfect_foresight' and settlement_date == @day")["revenue_gbp"].item()
    # Same MILP, same prices, same solver: equal up to the csv's 17 significant digits.
    assert out["totals"]["realized_revenue_gbp"] == pytest.approx(want, rel=1e-12, abs=1e-9)
    assert out["totals"]["expected_revenue_gbp"] == out["totals"]["realized_revenue_gbp"]


def test_forecast_schedule_matches_the_backtest_on_a_fully_priced_day() -> None:
    """Where every period has a price the backtest's tradable rule and the server's agree."""
    out = ok("optimise_battery", {"delivery_date": NORMAL, "prices": "forecast", "model": "chronos2",
                                  "target": "price", "scheme": "rolling"})
    b = pd.read_csv(s.RESULTS / "battery_daily.csv")
    want = b.query("strategy == 'chronos__price__rolling' and settlement_date == @NORMAL")
    assert out["totals"]["realized_revenue_gbp"] == pytest.approx(want["revenue_gbp"].item(), rel=1e-12)


def test_forecast_schedule_does_not_use_which_periods_later_had_a_price() -> None:
    out = ok("optimise_battery", {"delivery_date": "2026-07-27", "prices": "forecast"})
    actual = s.table().loc[s.rows_by_day()[date(2026, 7, 27)], "mid_price_gbp_per_mwh"]
    assert actual.isna().any()
    assert all(p["tradable"] for p in out["per_period"])


@pytest.mark.parametrize("day, n", [(NORMAL, 48), (SPRING, 46), (AUTUMN, 50)])
def test_wrong_length_prices_are_refused(day, n) -> None:
    for wrong in (n - 2, n + 2):
        text = error("optimise_battery", {"delivery_date": day, "prices": [50.0] * wrong})
        assert text.endswith(f"'prices' has {wrong} values but {day} has {n} settlement periods")
    out = ok("optimise_battery", {"delivery_date": day, "prices": [50.0] * n})
    assert len(out["per_period"]) == n


@pytest.mark.parametrize("args", [
    {"prices": "actual"},
    {"prices": "forecast", "model": "lightgbm", "target": "spread"},
    {"prices": "actual", "power_mw": 20, "energy_mwh": 30, "efficiency_each_way": 0.9,
     "max_cycles_per_day": 2.0, "initial_soc_frac": 0.1},
    {"prices": [float(x) for x in 60 + 40 * np.sin(np.arange(46) / 4)], "delivery_date": SPRING,
     "initial_soc_frac": 1.0},
])
def test_schedule_stays_within_power_energy_and_cycle_limits(args) -> None:
    args = {"delivery_date": AUTUMN, **args}
    out = ok("optimise_battery", args)
    spec = out["battery"]
    tol = 1e-6
    for p in out["per_period"]:
        assert -tol <= p["charge_mw"] <= spec["power_mw"] + tol
        assert -tol <= p["discharge_mw"] <= spec["power_mw"] + tol
        assert -tol <= p["soc_mwh"] <= spec["energy_mwh"] + tol
        assert min(p["charge_mw"], p["discharge_mw"]) <= tol  # never both at once
    start = spec["start_soc"] * spec["energy_mwh"]
    assert out["per_period"][-1]["soc_mwh"] == pytest.approx(start, abs=tol)  # backtest's end rule
    assert out["totals"]["cycles"] <= spec["max_cycles_per_day"] + tol


def test_battery_argument_bounds_are_enforced() -> None:
    assert "power_mw" in error("optimise_battery", {"delivery_date": NORMAL, "power_mw": 0})
    assert "efficiency_each_way" in error("optimise_battery",
                                          {"delivery_date": NORMAL, "efficiency_each_way": 1.2})
    assert "initial_soc_frac" in error("optimise_battery",
                                       {"delivery_date": NORMAL, "initial_soc_frac": -0.1})
