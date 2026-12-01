"""MCP server: day-ahead price forecasts and battery valuation, as of the decision time.

Usage:  uv run python -m power_price_forecast_agent.mcp_server      (stdio transport)

As-of replay only. For a historical delivery date D every answer is what the
backtest knew at D-1 10:00 UK (``timeutils.DECISION_LOCAL_TIME``):

* ``forecast_price`` serves the forecasts the experiment stored for D. Nothing is
  refitted, so the numbers are bit-for-bit the backtest's. Without model, target and
  scheme it serves the registered primary: the setting the eval gate computed by
  EVAL_PLAN.md's selection rule (``docs/gate_report.json``, ``selection.primary``),
  and it refuses if the gate has recorded none. Naming any of them gives a
  secondary analysis with the per-scheme setting the experiment chose
  (``data/results/metrics.csv``); missing ones are taken from the primary.
* ``explain_inputs`` re-selects every input vintage from the downloaded history and
  checks it against the modelling table.
* ``optimise_battery`` runs ``battery.dispatch`` (the backtest's MILP).

Data comes only through ``testlock.load_table`` and ``testlock.load_history``. Both
stop at the development period, and dates after it are refused and logged by
``testlock.authorise``. The server drops ``EVAL_UNLOCK_TEST`` from its own
environment, so it can never be the way to the test data.
"""

from __future__ import annotations

import inspect
import json
import os
from datetime import date
from functools import lru_cache
from typing import Annotated, Any, Callable, Literal, NamedTuple

import numpy as np
import pandas as pd
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field, ValidationError

from . import prereg, testlock
from . import windows as w
from .battery import HOURS, Battery, dispatch, revenue
from .dataset import KEY, _keyed, _utc
from .features import EXOG, GAS, TARGET
from .metrics import QCOLS, QUANTILES
from .models import context_end
from .neso_time import demand_publish_to_utc, embedded_to_utc
from .sources import sap_known_at
from .timeutils import LONDON, decision_time_utc, periods_in_day, sp_start_utc

RESULTS = prereg.ROOT / "data" / "results"
GATE_REPORT = prereg.ROOT / "docs" / "gate_report.json"

# Tool model name -> name in the experiment's result files.
MODELS = {"seasonal_naive": "seasonal_naive", "lightgbm": "lightgbm",
          "sarimax": "sarimax", "chronos2": "chronos"}
UNFITTED = {"seasonal_naive", "chronos"}  # one stored forecast ("all") serves every scheme
SCHEME_OF_PLAN = {"monthly_rolling": "rolling"}
PRIMARY_SCHEME = SCHEME_OF_PLAN[prereg.plan()["selection"]["scheme"]]

ModelName = Literal["seasonal_naive", "lightgbm", "sarimax", "chronos2"]
TargetName = Literal["price", "spread"]
SchemeName = Literal["holdout", "cv", "rolling"]
QFIELDS = [f"{c}_gbp_per_mwh" for c in QCOLS]
Analysis = Literal["registered_primary", "secondary"]
PRIMARY_NOTE = ("Leave model, target and scheme all out to get the registered primary (the primary the "
                "eval gate computed, docs/gate_report.json). Giving any of them is a secondary analysis "
                "with the experiment's per-scheme setting; missing ones are taken from the primary")


class Refusal(Exception):
    """A request the server will not answer; the message tells the agent why."""


# ======================================================================= inputs
class ForecastPriceInput(BaseModel):
    delivery_date: Annotated[date, Field(description="UK delivery (settlement) date, YYYY-MM-DD")]
    model: Annotated[ModelName | None, Field(description=f"Forecasting model. {PRIMARY_NOTE}")] = None
    target: Annotated[TargetName | None, Field(
        description="What the model was fitted to. 'spread' = price - 2.0 x known gas SAP; "
                    "the output is converted back to power GBP/MWh either way")] = None
    scheme: Annotated[SchemeName | None, Field(
        description=f"Evaluation scheme. '{PRIMARY_SCHEME}' is the primary scheme in EVAL_PLAN.md; "
                    "the others are exploratory")] = None


class ExplainInputsInput(BaseModel):
    delivery_date: Annotated[date, Field(description="UK delivery (settlement) date, YYYY-MM-DD")]


FinitePrice = Annotated[float, Field(allow_inf_nan=False)]


class OptimiseBatteryInput(BaseModel):
    delivery_date: Annotated[date, Field(description="UK delivery (settlement) date, YYYY-MM-DD")]
    prices: Annotated[Literal["forecast", "actual"] | list[FinitePrice], Field(
        description="'forecast': median of forecast_price(model, target, scheme); 'actual': realised "
                    "MID prices (perfect foresight); or a list of GBP/MWh, one per settlement period")
    ] = "forecast"
    model: Annotated[ModelName | None, Field(
        description=f"Used when prices='forecast'. {PRIMARY_NOTE}")] = None
    target: Annotated[TargetName | None, Field(description="Used when prices='forecast'")] = None
    scheme: Annotated[SchemeName | None, Field(description="Used when prices='forecast'")] = None
    power_mw: Annotated[float, Field(gt=0, description="Grid-side charge/discharge limit, MW")] = 50.0
    energy_mwh: Annotated[float, Field(gt=0, description="Usable energy capacity, MWh")] = 100.0
    efficiency_each_way: Annotated[float, Field(gt=0, le=1, description="Charge and discharge "
                                                "efficiency each (round trip = square)")] = 0.95
    max_cycles_per_day: Annotated[float, Field(gt=0, description="Energy discharged from the "
                                               "battery per day / energy_mwh, at most")] = 1.0
    initial_soc_frac: Annotated[float, Field(ge=0, le=1, description="State of charge at the "
                                             "start of the day as a fraction of energy_mwh; the "
                                             "day must end at the same level")] = 0.5


# ====================================================================== outputs
class ForecastRow(BaseModel):
    settlement_period: int
    start_utc: str
    q05_gbp_per_mwh: float | None
    q10_gbp_per_mwh: float | None
    q20_gbp_per_mwh: float | None
    q30_gbp_per_mwh: float | None
    q40_gbp_per_mwh: float | None
    q50_gbp_per_mwh: float | None
    q60_gbp_per_mwh: float | None
    q80_gbp_per_mwh: float | None
    q90_gbp_per_mwh: float | None
    q95_gbp_per_mwh: float | None


class ForecastPriceOutput(BaseModel):
    delivery_date: str
    decision_time_utc: str
    model: ModelName
    target: TargetName
    scheme: SchemeName
    config: str = Field(description="Setting the experiment chose for this model, target and scheme")
    window: str = Field(description="Stored fit/forecast window the rows come from")
    gate_passed: bool = Field(description="EVAL_PLAN.md section 7 gate (docs/gate_report.json)")
    data_period: Literal["development", "holdout"]
    day_used_to_choose_setting: bool = Field(
        description="True if this day was in the series the setting was chosen on (in-sample). "
                    "For the primary that is EVAL_PLAN.md's selection period. For secondary "
                    "requests it follows the experiment's per-scheme choice period (rolling: 2025), "
                    "but every rolling day from 2025-01-01 to 2026-10-31 was scored when the gate "
                    "chose the primary")
    analysis: Analysis = Field(
        description="'registered_primary' exactly when is_registered_primary is true: the response is "
                    "the gate's computed primary. Always so when model, target and scheme are all left "
                    "out. 'secondary': any other setting; exploratory, not the primary")
    is_registered_primary: bool = Field(
        description="True if model, target, scheme and config equal the primary the eval gate "
                    "computed by EVAL_PLAN.md's selection rule (docs/gate_report.json)")
    registered_primary: str = Field(description="The gate's computed primary, model/target/scheme/config")
    quantile_levels: list[float]
    rows: list[ForecastRow]


class InputVintage(BaseModel):
    column: str
    source_dataset: str
    periods: int = Field(description="Rows of the modelling table on this day the column fills")
    publish_time_utc_first: str | None = Field(description="Earliest publication among the "
                                               "vintages used (after neso_time conversion)")
    publish_time_utc_last: str | None = Field(description="Latest publication among the vintages used")
    later_vintages_ignored: int | None = Field(
        description="Publications for this day issued after the decision time and not used")
    periods_from_fallback: int = Field(
        description="Periods filled by dataset.demand_fallback because no forecast was out")
    latest_vintage_at_or_before_decision: bool | None = Field(
        description="True if the table holds, for every period, the value of the newest "
                    "publication at or before the decision time. None: no publication stamp")
    note: str


class GasDay(BaseModel):
    gas_day: str = Field(description="Gas day (05:00-05:00 UK) behind known_gas_sap_gbp_per_mwh_th")
    published_utc: str
    sap_gbp_per_mwh_th: float
    matches_table: bool


class Period(BaseModel):
    settlement_date: str
    settlement_period: int
    start_utc: str


class ExplainInputsOutput(BaseModel):
    delivery_date: str
    decision_time_utc: str
    data_period: Literal["development", "holdout"]
    inputs: list[InputVintage]
    known_gas: GasDay
    history_ends_before_utc: str = Field(
        description="Target history stops before this instant (D-1 08:00 UK)")
    last_history_period: Period
    last_priced_period: Period = Field(description="Last period in the history with a MID price")


class BatteryPeriod(BaseModel):
    settlement_period: int
    start_utc: str
    price_used_gbp_per_mwh: float | None
    tradable: bool
    charge_mw: float
    discharge_mw: float
    soc_mwh: float = Field(description="State of charge at the end of the period")


class BatteryTotals(BaseModel):
    expected_revenue_gbp: float = Field(description="Revenue at the prices the schedule used")
    realized_revenue_gbp: float | None = Field(description="Same schedule at realised MID prices")
    charged_mwh: float
    discharged_mwh: float
    cycles: float = Field(description="discharged_mwh / efficiency / energy_mwh, as the backtest")


class OptimiseBatteryOutput(BaseModel):
    delivery_date: str
    decision_time_utc: str
    data_period: Literal["development", "holdout"]
    gate_passed: bool
    prices: str = Field(description="'actual', 'list' or 'forecast:<model>/<target>/<scheme>/<config>'")
    analysis: Analysis | None = Field(
        description="For forecast prices, as forecast_price's 'analysis'; null for actual or list prices")
    tradable_rule: str
    battery: dict[str, float]
    per_period: list[BatteryPeriod]
    totals: BatteryTotals


# ======================================================================== data
@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    return testlock.load_table()


@lru_cache(maxsize=1)
def rows_by_day() -> dict[date, np.ndarray]:
    days = table()["settlement_date"].dt.date
    return {d: np.asarray(idx) for d, idx in days.groupby(days).indices.items()}


@lru_cache(maxsize=1)
def chosen_configs() -> dict[tuple[str, str, str], str]:
    m = pd.read_csv(RESULTS / "metrics.csv").query("part == 'test'")
    return {(r.model, r.target, r.scheme): r.config for r in m.itertuples()}


def raw_gate_report() -> Any:
    """The parsed gate report as written, or None if it is missing or not JSON."""
    try:
        return json.loads(GATE_REPORT.read_text())
    except (OSError, ValueError):
        return None


def gate_report() -> dict:
    report = raw_gate_report()
    return report if isinstance(report, dict) else {}


def gate_passed() -> bool:
    """True only when the report says ``"passed": true``; a string, number or null is not a pass."""
    return gate_report().get("passed") is True


def gate_primary() -> dict | None:
    """The primary the gate computed with selection.py, or None before such a run."""
    selection = gate_report().get("selection")
    return selection.get("primary") if isinstance(selection, dict) else None


def iso(t) -> str:
    return pd.Timestamp(t).isoformat()


def check_day(day: date, tool: str) -> np.ndarray:
    """Table rows of ``day``; refuse (and log) anything past the development period."""
    end = testlock.development_end()
    if day > end:
        plan = prereg.plan()
        t0, t1 = (date.fromisoformat(plan["test"][k]) for k in ("start", "end"))
        if t0 <= day <= t1:
            why = f"is in the locked holdout window {t0} to {t1} (EVAL_PLAN.md)"
        elif day < t0:
            why = f"is in the unscored buffer between the development period and the test window (EVAL_PLAN.md)"
        else:
            why = f"is after the test window {t0} to {t1} (EVAL_PLAN.md)"
        log_refusal(f"mcp_server {tool}: delivery_date {day}")
        raise Refusal(f"delivery_date {day} {why}. This server only replays development data, "
                      f"delivery dates up to {end}.")
    rows = rows_by_day().get(day)
    if rows is None:
        first = min(rows_by_day())
        raise Refusal(f"delivery_date {day} is not in the modelling table, which covers {first} to {end}")
    return rows


def log_refusal(reason: str) -> None:
    """Record the request in docs/test_access_log.jsonl through testlock. The unlock
    variable is removed first, so this always refuses."""
    os.environ.pop(testlock.ENV, None)
    try:
        testlock.authorise(reason)
    except testlock.TestDataLocked:
        pass


def scheme_window(day: date, model: str, scheme: str) -> str:
    windows = {"rolling": w.rolling(), "holdout": w.holdout(), "cv": w.cv_folds() + w.static()}[scheme]
    for x in windows:
        if x.start <= day.isoformat() <= x.end:
            return "all" if model in UNFITTED else x.name
    raise Refusal(f"delivery_date {day} has no stored '{scheme}' forecast: that scheme forecasts "
                  f"{windows[0].start} to {windows[-1].end}. Pick a date in that range or another scheme")


def used_to_choose(day: date, scheme: str) -> bool:
    _, first, last = w.series()[w.SCHEMES[scheme][0]]
    return first <= day.isoformat() <= last


# ===================================================================== setting
TOOL_NAME = {v: k for k, v in MODELS.items()}  # result-file model name -> tool model name
NO_PRIMARY = ("the eval gate has not recorded a computed primary in docs/gate_report.json "
              "(selection.primary), so there is no registered primary to serve and none is assumed. "
              "Run `uv run python -m power_price_forecast_agent.gate`, or name all of model, target and "
              "scheme for a secondary analysis")


class Setting(NamedTuple):
    model: str  # tool name
    stored: str  # name in the result files
    target: str
    scheme: str
    config: str
    is_primary: bool


def primary_setting() -> tuple[str, str, str, str] | None:
    """(stored model, target, scheme, config) of the gate's computed primary, or None if
    the gate recorded none. A primary this server cannot serve is refused."""
    def unservable(what: str) -> Refusal:
        return Refusal(f"the gate's computed primary in docs/gate_report.json is not one this server "
                       f"can serve ({what}); name all of model, target and scheme for a secondary analysis")

    report = raw_gate_report()
    if report is None:
        return None
    if not isinstance(report, dict):
        raise unservable(f"the report is a JSON {type(report).__name__}, not an object")
    selection = report.get("selection")
    if selection is None:
        return None
    if not isinstance(selection, dict):
        raise unservable(f"'selection' is a JSON {type(selection).__name__}, not an object")
    p = selection.get("primary")
    if p is None or p == {}:
        return None
    if not isinstance(p, dict):
        raise unservable(f"'selection.primary' is {p!r}, not an object")
    plan_scheme = selection.get("scheme", prereg.plan()["selection"]["scheme"])
    if not isinstance(plan_scheme, str) or plan_scheme not in SCHEME_OF_PLAN:
        raise unservable(f"scheme {plan_scheme!r}")
    model, target, config = (p.get(k) for k in ("model", "target", "config"))
    if not isinstance(model, str) or model not in TOOL_NAME:
        raise unservable(f"model {model!r}")
    if not isinstance(target, str) or target not in ("price", "spread"):
        raise unservable(f"target {target!r}")
    if not isinstance(config, str):
        raise unservable(f"config {config!r}")
    return model, target, SCHEME_OF_PLAN[plan_scheme], config


def required_primary() -> tuple[str, str, str, str]:
    primary = primary_setting()
    if primary is None:
        raise Refusal(NO_PRIMARY)
    return primary


def resolve(model: str | None, target: str | None, scheme: str | None) -> Setting:
    """No model, target or scheme: the gate's computed primary, with its config. Otherwise a
    secondary analysis with the experiment's per-scheme config; missing arguments are taken
    from the primary. Never a silent fallback when the gate has no primary."""
    if model is None and target is None and scheme is None:
        stored, target, scheme, config = required_primary()
        return Setting(TOOL_NAME[stored], stored, target, scheme, config, True)
    if None in (model, target, scheme):  # partial: fill from the primary, so it must exist
        primary = required_primary()
        p_stored, p_target, p_scheme, _ = primary
        model = TOOL_NAME[p_stored] if model is None else model
        target = p_target if target is None else target
        scheme = p_scheme if scheme is None else scheme
    else:  # fully explicit: needs no primary; flagged only if it equals a servable one
        try:
            primary = primary_setting()
        except Refusal:
            primary = None
    stored = MODELS[model]
    config = chosen_configs()[stored, target, scheme]
    return Setting(model, stored, target, scheme, config, (stored, target, scheme, config) == primary)


def registered_primary_label() -> str:
    try:
        primary = primary_setting()
    except Refusal as err:
        return f"unservable: {err}"
    if primary is None:
        return "unknown: the eval gate has not recorded a computed primary (run power_price_forecast_agent.gate)"
    return "/".join(primary)


def in_selection_period(day: date) -> bool:
    s = prereg.plan()["selection"]
    return s["start"] <= day.isoformat() <= s["end"]


# ==================================================================== forecast
@lru_cache(maxsize=512)
def forecast(day: date, setting: Setting) -> ForecastPriceOutput:
    rows = check_day(day, "forecast_price")
    model, stored, target, scheme, config = setting[:5]
    window = scheme_window(day, stored, scheme)
    f = pd.read_parquet(RESULTS / "forecasts" / f"{stored}__{target}.parquet",
                        filters=[("window", "==", window), ("config", "==", config),
                                 ("row", ">=", int(rows[0])), ("row", "<=", int(rows[-1]))])
    f = f.sort_values("row")
    if setting.is_primary and f.empty:
        raise Refusal(f"the gate's computed primary {stored}/{target}/{scheme}/{config} has no stored "
                      f"forecast for {day} (window {window}) in data/results/forecasts/{stored}__{target}"
                      ".parquet. The primary is served only from its stored forecasts, so this is "
                      "refused and no other setting is substituted")
    if not np.array_equal(f["row"].to_numpy(), rows):
        raise Refusal(f"stored {model} {target} forecast for {day} is incomplete "
                      f"({len(f)} of {len(rows)} periods)")
    q = f[QCOLS].to_numpy(dtype=float)  # float32 on disk, exact in float64
    tol = prereg.plan()["gate"]["quantile_tolerance"]
    steps = np.diff(q, axis=1)
    if (steps[np.isfinite(steps)] < -tol).any():
        raise Refusal(f"stored {model} {target} quantiles for {day} cross; not served")

    tab = table().iloc[rows]
    out_rows = []
    for sp, start, values in zip(tab["settlement_period"], tab["start_utc"], q):
        cells = {k: (float(v) if np.isfinite(v) else None) for k, v in zip(QFIELDS, values)}
        out_rows.append(ForecastRow(settlement_period=int(sp), start_utc=iso(start), **cells))
    return ForecastPriceOutput(
        delivery_date=day.isoformat(), decision_time_utc=iso(decision_time_utc(day)),
        model=model, target=target, scheme=scheme, config=config, window=window,
        gate_passed=gate_passed(), data_period="development",
        day_used_to_choose_setting=(in_selection_period(day) if setting.is_primary
                                    else used_to_choose(day, scheme)),
        analysis="registered_primary" if setting.is_primary else "secondary",
        is_registered_primary=setting.is_primary, registered_primary=registered_primary_label(),
        quantile_levels=[float(x) for x in QUANTILES], rows=out_rows)


def forecast_response(day: date, setting: Setting) -> ForecastPriceOutput:
    """A deep copy of the cached forecast (a caller can never change the cache), with the
    gate report's fields read now, not when it was cached."""
    return forecast(day, setting).model_copy(deep=True, update={
        "gate_passed": gate_passed(), "registered_primary": registered_primary_label()})


def forecast_price_impl(a: ForecastPriceInput) -> ForecastPriceOutput:
    check_day(a.delivery_date, "forecast_price")  # refuse and log a locked date before anything else
    return forecast_response(a.delivery_date, resolve(a.model, a.target, a.scheme))


# ====================================================================== inputs
@lru_cache(maxsize=None)
def history(name: str) -> pd.DataFrame:
    """A history source with ``settlement_date`` and ``issued_utc`` (UTC)."""
    raw = testlock.load_history(name)
    if name == "demand_forecast_da":
        df = _keyed(raw, "Date", "Settlement_Period")
        df["issued_utc"] = demand_publish_to_utc(df["Publish_Datetime"])
        df["value"] = pd.to_numeric(df["Demand_Forecast"])
    elif name == "embedded":
        df = _keyed(raw, "SETTLEMENT_DATE", "SETTLEMENT_PERIOD")
        df["issued_utc"] = embedded_to_utc(df["Forecast_Datetime"])
    elif name == "windfor":
        df = raw.copy()
        df["issued_utc"] = _utc(df["publishTime"])
        df["hour_start_utc"] = _utc(df["startTime"])
        df["settlement_date"] = df["hour_start_utc"].dt.tz_convert(LONDON).dt.date
        df["value"] = df["generation"]
    elif name in ("ocnmfd", "ocnmfd2"):
        df = raw.copy()
        df["settlement_date"] = pd.to_datetime(df["forecastDate"]).dt.date
        df["issued_utc"] = _utc(df["publishTime"])
        df["value"] = df["surplus" if name == "ocnmfd" else "margin"]
    elif name == "sap":
        df = raw.copy()
        df["gas_day"] = pd.to_datetime(df["gas_day"]).dt.date
        return df
    else:
        raise ValueError(name)
    return df


def same(a: np.ndarray, b: np.ndarray) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def vintage(column: str, source: str, day: date, cutoff: pd.Timestamp, key: str,
            value: str, expected: pd.Series, note: str, fallback: bool = False) -> InputVintage:
    """Newest publication per ``key`` at or before ``cutoff``, compared with the
    table's ``expected`` (indexed by ``key``)."""
    df = history(source)
    df = df[df["settlement_date"] == day]
    before = df[df["issued_utc"] <= cutoff]
    chosen = before.sort_values("issued_utc").drop_duplicates(key, keep="last").set_index(key)
    later = df.loc[df["issued_utc"] > cutoff, "issued_utc"].nunique()
    got = chosen[value].reindex(expected.index).to_numpy(dtype=float)
    want = expected.to_numpy(dtype=float)
    missing = np.isnan(got)
    n_fallback = int(missing.sum()) if fallback else 0
    ok = same(got[~missing], want[~missing]) if fallback else same(got, want)
    return InputVintage(
        column=column, source_dataset=SOURCES[source], periods=len(expected),
        publish_time_utc_first=iso(chosen["issued_utc"].min()) if len(chosen) else None,
        publish_time_utc_last=iso(chosen["issued_utc"].max()) if len(chosen) else None,
        later_vintages_ignored=int(later), periods_from_fallback=n_fallback,
        latest_vintage_at_or_before_decision=ok, note=note)


SOURCES = {
    "demand_forecast_da": "NESO Day Ahead Half Hourly Demand Forecast (Publish_Datetime)",
    "embedded": "NESO Embedded Wind & Solar Forecast Archive (Forecast_Datetime)",
    "windfor": "Elexon Insights WINDFOR (publishTime)",
    "ocnmfd": "Elexon Insights OCNMFD (publishTime)",
    "ocnmfd2": "Elexon Insights OCNMFD2 (publishTime)",
}


def explain(day: date) -> ExplainInputsOutput:
    rows = check_day(day, "explain_inputs")
    tab = table().iloc[rows]
    decision = pd.Timestamp(decision_time_utc(day))
    sp = tab.set_index("settlement_period")
    neso = "stamp converted by neso_time (UK clock before June 2026, UTC after)"
    inputs: list[InputVintage] = []
    for c in ["fc_temp_c", "fc_wind100m_ms", "fc_ghi_wm2"]:
        inputs.append(InputVintage(
            column=c, source_dataset="Open-Meteo Previous Runs API, GFS previous_day2, mean of 5 GB points",
            periods=len(tab), publish_time_utc_first=None, publish_time_utc_last=None,
            later_vintages_ignored=None, periods_from_fallback=0,
            latest_vintage_at_or_before_decision=None,
            note="No publication stamp is stored. previous_day2 is the run from two days before each "
                 "hour, assumed public by the decision time (README Conventions); not checked here"))
    inputs.append(vintage("fc_demand_nd_da_mw", "demand_forecast_da", day, decision,
                          "settlement_period", "value", sp["fc_demand_nd_da_mw"],
                          f"Latest per settlement period; {neso}. Periods with no forecast out by "
                          "the decision time use D-7 outturn adjusted by embedded forecasts",
                          fallback=True))
    hourly = tab.assign(hour_start_utc=tab["start_utc"].dt.floor("h")) \
        .drop_duplicates("hour_start_utc").set_index("hour_start_utc")["fc_wind_bm_mw"]
    windfor = vintage("fc_wind_bm_mw", "windfor", day, decision, "hour_start_utc", "value",
                      hourly, "Hourly; latest per hour, both half-hours take the hour's value")
    windfor.periods = len(tab)
    inputs.append(windfor)
    for c, raw in [("fc_embedded_wind_mw", "EMBEDDED_WIND_FORECAST"),
                   ("fc_embedded_solar_mw", "EMBEDDED_SOLAR_FORECAST")]:
        inputs.append(vintage(c, "embedded", day, decision, "settlement_period", raw, sp[c],
                              f"Latest per settlement period; {neso}"))
    for c, source in [("fc_surplus_daily_mw", "ocnmfd"), ("fc_margin_daily_mw", "ocnmfd2")]:
        v = vintage(c, source, day, decision, "settlement_date", "value",
                    pd.Series([tab[c].iloc[0]], index=[day]), "One value per delivery day")
        v.periods = len(tab)
        inputs.append(v)

    sap = sap_known_at(history("sap"), decision.to_pydatetime())
    table_gas = tab[GAS].to_numpy(dtype=float)
    inputs.append(InputVintage(
        column=GAS, source_dataset="National Gas SAP, Actual Day (PUBOB603)", periods=len(tab),
        publish_time_utc_first=iso(sap["published_utc"]), publish_time_utc_last=iso(sap["published_utc"]),
        later_vintages_ignored=None, periods_from_fallback=0,
        latest_vintage_at_or_before_decision=same(table_gas, np.full(len(tab), sap["sap_gbp_per_mwh_th"])),
        note=f"Newest gas day published by the decision time: gas day {sap['gas_day']}"))
    inputs.append(InputVintage(
        column="is_holiday", source_dataset="gov.uk bank holidays JSON", periods=len(tab),
        publish_time_utc_first=None, publish_time_utc_last=None, later_vintages_ignored=None,
        periods_from_fallback=0, latest_vintage_at_or_before_decision=None,
        note="Calendar, fixed long in advance"))
    assert [i.column for i in inputs] == EXOG

    df = table()
    end = context_end(df, pd.Timestamp(day))
    priced = np.flatnonzero(np.isfinite(df[TARGET].to_numpy()[:end]))

    def period(i: int) -> Period:
        r = df.iloc[i]
        return Period(settlement_date=r["settlement_date"].date().isoformat(),
                      settlement_period=int(r["settlement_period"]), start_utc=iso(r["start_utc"]))

    limit = (pd.Timestamp(day) - pd.Timedelta(days=1) + pd.Timedelta(hours=8)).tz_localize(LONDON)
    return ExplainInputsOutput(
        delivery_date=day.isoformat(), decision_time_utc=iso(decision), data_period="development",
        inputs=inputs,
        known_gas=GasDay(gas_day=sap["gas_day"].isoformat(), published_utc=iso(sap["published_utc"]),
                         sap_gbp_per_mwh_th=float(sap["sap_gbp_per_mwh_th"]),
                         matches_table=inputs[-2].latest_vintage_at_or_before_decision),
        history_ends_before_utc=iso(limit.tz_convert("UTC")),
        last_history_period=period(end - 1), last_priced_period=period(int(priced[-1])))


def explain_inputs_impl(a: ExplainInputsInput) -> ExplainInputsOutput:
    return explain(a.delivery_date)


# ===================================================================== battery
def optimise_battery_impl(a: OptimiseBatteryInput) -> OptimiseBatteryOutput:
    day = a.delivery_date
    rows = check_day(day, "optimise_battery")
    n = periods_in_day(day)
    actual = table()[TARGET].to_numpy(dtype=float)[rows]
    if isinstance(a.prices, list):
        if len(a.prices) != n:
            raise Refusal(f"'prices' has {len(a.prices)} values but {day} has {n} settlement periods")
        price, tradable, label = np.array(a.prices, float), np.ones(n, bool), "list"
        rule, analysis = "every period", None
    elif a.prices == "actual":
        price, label, analysis = actual, "actual", None
        tradable = np.isfinite(actual)
        rule = "periods with a realised MID price (as the backtest's perfect foresight)"
    else:
        f = forecast_response(day, resolve(a.model, a.target, a.scheme))
        price = np.array([np.nan if r.q50_gbp_per_mwh is None else r.q50_gbp_per_mwh for r in f.rows])
        tradable = np.isfinite(price)
        label, analysis = f"forecast:{f.model}/{f.target}/{f.scheme}/{f.config}", f.analysis
        rule = "periods with a forecast median (known at the decision time)"
    battery = Battery(power_mw=a.power_mw, energy_mwh=a.energy_mwh,
                      charge_eff=a.efficiency_each_way, discharge_eff=a.efficiency_each_way,
                      max_cycles_per_day=a.max_cycles_per_day, start_soc=a.initial_soc_frac)
    charge, discharge = dispatch(price, battery, tradable=tradable)
    soc = battery.start_soc * battery.energy_mwh + np.cumsum(
        charge * battery.charge_eff * HOURS - discharge * HOURS / battery.discharge_eff)
    tab = table().iloc[rows]
    per = [BatteryPeriod(settlement_period=int(sp), start_utc=iso(t),
                         price_used_gbp_per_mwh=float(p) if np.isfinite(p) else None,
                         tradable=bool(ok), charge_mw=float(c), discharge_mw=float(d), soc_mwh=float(s))
           for sp, t, p, ok, c, d, s in zip(tab["settlement_period"], tab["start_utc"], price,
                                            tradable, charge, discharge, soc)]
    discharged = float(discharge.sum() * HOURS)
    return OptimiseBatteryOutput(
        delivery_date=day.isoformat(), decision_time_utc=iso(decision_time_utc(day)),
        data_period="development", gate_passed=gate_passed(), prices=label, analysis=analysis,
        tradable_rule=rule,
        battery={k: float(v) for k, v in battery.__dict__.items()}, per_period=per,
        totals=BatteryTotals(
            expected_revenue_gbp=revenue(charge, discharge, price),
            realized_revenue_gbp=revenue(charge, discharge, actual) if np.isfinite(actual).any() else None,
            charged_mwh=float(charge.sum() * HOURS), discharged_mwh=discharged,
            cycles=discharged / battery.discharge_eff / battery.energy_mwh))


# ======================================================================= server
def _message(err: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in err.errors())


def _flat_tool(name: str, doc: str, model: type[BaseModel], impl: Callable[[Any], BaseModel],
               out: type[BaseModel]) -> Callable:
    """A tool whose arguments are the fields of ``model`` (so the schema is flat and
    each field keeps its type, bounds and description), validated by ``model``."""
    params = []
    for field, info in model.model_fields.items():
        annotation = Annotated[(info.annotation, *info.metadata, Field(description=info.description))]
        params.append(inspect.Parameter(
            field, inspect.Parameter.KEYWORD_ONLY, annotation=annotation,
            default=inspect.Parameter.empty if info.is_required() else info.default))

    def tool(**kwargs):
        try:
            return impl(model(**kwargs))
        except ValidationError as err:
            raise ToolError(_message(err)) from None
        except Refusal as err:
            raise ToolError(str(err)) from None
        except Exception as err:  # never a traceback to the agent
            raise ToolError(f"{name} failed: {type(err).__name__}: {err}") from None

    tool.__name__, tool.__doc__ = name, doc
    tool.__signature__ = inspect.Signature(params, return_annotation=out)
    tool.__annotations__ = {p.name: p.annotation for p in params} | {"return": out}
    return tool


def create_server() -> MCPServer:
    os.environ.pop(testlock.ENV, None)  # this process can never unlock test data
    server = MCPServer("power-price-forecast", instructions=(
        "As-of replay of GB day-ahead power price forecasts and battery valuation. For delivery "
        "date D every tool uses only what was knowable at D-1 10:00 UK. Development data only "
        f"(to {testlock.development_end()}); check gate_passed before quoting any number. Leave "
        "model, target and scheme out to get the registered primary; anything else is a secondary "
        "analysis (see each response's 'analysis')."))
    for name, doc, model, impl, out in [
        ("forecast_price",
         "Quantile forecast (GBP/MWh of power) for each settlement period of a delivery date, as the "
         "backtest made it at D-1 10:00 UK. With no model, target or scheme: the registered primary's "
         "stored forecast. Otherwise the stored forecast of the experiment's per-scheme setting, "
         "labelled secondary. Nothing is refitted.",
         ForecastPriceInput, forecast_price_impl, ForecastPriceOutput),
        ("explain_inputs",
         "Where each model input for a delivery date came from: source, publication time of the vintage "
         "used, whether it was the newest at or before the decision time, the gas day behind the known "
         "gas price and the last price period in the history.",
         ExplainInputsInput, explain_inputs_impl, ExplainInputsOutput),
        ("optimise_battery",
         "Battery schedule for one delivery date from the backtest's MILP, at forecast (median), actual "
         "(perfect foresight) or given prices. Forecast prices are the registered primary's unless "
         "model, target or scheme is given. Starts and ends the day at initial_soc_frac.",
         OptimiseBatteryInput, optimise_battery_impl, OptimiseBatteryOutput),
    ]:
        server.add_tool(_flat_tool(name, doc, model, impl, out), name=name, description=doc)
    return server


def main() -> None:
    create_server().run()


if __name__ == "__main__":
    main()
