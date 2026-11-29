"""Pull one week of GB market + forecast data into a single half-hourly table.

Usage:  uv run python -m power_price_forecast_agent.build_week 2026-11-01
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import sources as src
from . import testlock
from .timeutils import LONDON, decision_time_utc, week_grid

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
KEY = ["settlement_date", "settlement_period"]

# column -> (role, source, description).
# role: target | actual | forecast | lagged | calendar | meta
DICTIONARY: dict[str, tuple[str, str, str]] = {
    "start_utc": ("meta", "derived", "Settlement period start, UTC"),
    "start_uk_local": ("meta", "derived", "Settlement period start, Europe/London (label only)"),
    "settlement_date": ("meta", "Elexon/NESO", "GB settlement date (local day)"),
    "settlement_period": ("meta", "Elexon/NESO", "Settlement period 1..48 (46/50 on clock-change days)"),
    "decision_time_utc": ("meta", "derived", "Info cut-off for this delivery day: D-1 10:00 UK"),
    "mid_price_gbp_per_mwh": ("target", "Elexon MID (APXMIDP)", "Market Index Price, GBP/MWh - forecast target"),
    "mid_volume_mwh": ("actual", "Elexon MID (APXMIDP)", "Volume traded in the index, MWh"),
    "ssp_gbp_per_mwh": ("actual", "Elexon DISEBSP", "System Sell Price (imbalance), GBP/MWh"),
    "sbp_gbp_per_mwh": ("actual", "Elexon DISEBSP", "System Buy Price (imbalance), GBP/MWh (= SSP under single pricing)"),
    "niv_mwh": ("actual", "Elexon DISEBSP", "Net Imbalance Volume, MWh (+ = system short)"),
    "imb_price_derivation_code": ("actual", "Elexon DISEBSP", "Price derivation code"),
    "demand_nd_mw": ("actual", "NESO Historic Demand", "National Demand outturn, MW"),
    "demand_tsd_mw": ("actual", "NESO Historic Demand", "Transmission System Demand outturn, MW"),
    "embedded_wind_est_mw": ("actual", "NESO Historic Demand", "Embedded wind generation (NESO estimate), MW"),
    "embedded_solar_est_mw": ("actual", "NESO Historic Demand", "Embedded solar generation (NESO estimate), MW"),
    "demand_actual_indicator": ("meta", "NESO Historic Demand", "A = actual, F = forecast"),
    "fc_demand_nd_da_mw": ("forecast", "NESO Day-Ahead HH Demand Forecast", "Day-ahead National Demand forecast, MW"),
    "fc_demand_issued_utc": ("forecast", "NESO Day-Ahead HH Demand Forecast", "Publish time of that forecast, UTC"),
    "fc_embedded_wind_mw": ("forecast", "NESO Embedded Wind & Solar Forecast Archive", "Embedded wind forecast, MW (latest vintage <= decision time)"),
    "fc_embedded_solar_mw": ("forecast", "NESO Embedded Wind & Solar Forecast Archive", "Embedded solar forecast, MW (latest vintage <= decision time)"),
    "fc_embedded_issued_utc": ("forecast", "NESO Embedded Wind & Solar Forecast Archive", "Issue time of the vintage used, UTC"),
    "fc_wind_bm_mw": ("forecast", "Elexon WINDFOR", "Wind forecast, MW, for wind farms visible to NESO with operational metering (embedded wind not included). Hourly value repeated on both half-hours"),
    "fc_wind_bm_issued_utc": ("forecast", "Elexon WINDFOR", "Publish time of that forecast, UTC"),
    "fc_surplus_daily_mw": ("forecast", "Elexon OCNMFD", "Forecast generating-plant demand surplus at the day's peak half-hour, MW. One value per day"),
    "fc_surplus_daily_issued_utc": ("forecast", "Elexon OCNMFD", "Publish time of that forecast, UTC"),
    "fc_margin_daily_mw": ("forecast", "Elexon OCNMFD2", "Forecast generating-plant demand margin at the day's peak half-hour, MW. One value per day"),
    "fc_margin_daily_issued_utc": ("forecast", "Elexon OCNMFD2", "Publish time of that forecast, UTC"),
    "gas_sap_gbp_per_mwh_th": ("actual", "National Gas SAP (PUBOB603)", "Gas System Average Price for the gas day (05:00-05:00 UK) containing the period, GBP per thermal MWh (= p/kWh x 10). Not known at decision time"),
    "known_gas_sap_gbp_per_mwh_th": ("lagged", "National Gas SAP (PUBOB603)", "Newest SAP published by the decision time, GBP per thermal MWh. Safe to use as a model input"),
    "known_gas_sap_gas_day": ("lagged", "National Gas SAP (PUBOB603)", "Gas day that the known SAP refers to"),
    "known_gas_sap_published_utc": ("lagged", "National Gas SAP (PUBOB603)", "Publish time of the known SAP value, UTC"),
    "is_holiday_england_wales": ("calendar", "gov.uk bank holidays", "1 = bank holiday in England and Wales"),
    "is_holiday_scotland": ("calendar", "gov.uk bank holidays", "1 = bank holiday in Scotland"),
}

# Generation by fuel type (FUELHH). Names: Elexon "List of Fuel types" and
# /reference/interconnectors/all. Interconnector sign: NESO Historic Demand Data.
FUEL_LIST_URL = "https://www.elexon.co.uk/bsc/documents/data/list-of-fuel-types/"
INTERCONNECTOR_URL = f"{src.ELEXON}/reference/interconnectors/all"
NESO_SIGN_URL = "https://www.neso.energy/data-portal/historic-demand-data"

FUELS = {
    "biomass": "Biomass generation",
    "ccgt": "Combined-Cycle Gas Turbine generation",
    "coal": "Coal generation",
    "npshyd": "Hydro generation (non-pumped storage)",
    "nuclear": "Nuclear generation",
    "ocgt": "Open-Cycle Gas Turbine generation",
    "oil": "Oil generation",
    "other": "Other: anything not in the other fuel types",
    "ps": "Pumped storage net output",
    "wind": "Wind generation",
}
INTERCONNECTORS = {  # code -> (Elexon name, connected market)
    "intelec": ("ElecLink", "France"),
    "intew": ("East-West", "Ireland"),
    "intfr": ("IFA", "France"),
    "intgrnl": ("Greenlink", "Ireland"),
    "intifa2": ("IFA2", "France"),
    "intirl": ("Moyle", "Northern Ireland"),
    "intned": ("BritNed", "Netherlands"),
    "intnem": ("Nemo Link", "Belgium"),
    "intnsl": ("North Sea Link", "Norway"),
    "intvkl": ("Viking Link", "Denmark"),
}


def describe(col: str) -> tuple[str, str, str]:
    """(role, source, description) for any column of the joined table."""
    if col in DICTIONARY:
        return DICTIONARY[col]
    if col.startswith("gen_"):
        code = col.removeprefix("gen_").removesuffix("_mw")
        if code in INTERCONNECTORS:
            name, market = INTERCONNECTORS[code]
            text = (f"{name} interconnector with {market}: average flow, MW. "
                    "+ = import into GB, - = export from GB")
        elif code in FUELS:
            text = f"{FUELS[code]}: half-hour average outturn, MW"
            if code == "ps":
                text += ". + = generating, - = pumping"
        else:
            raise KeyError(f"no description for FUELHH fuel type {code!r}")
        return ("actual", "Elexon FUELHH", text)
    return _describe_weather(col)


def reference_url(col: str) -> str:
    """Where a gen_ description comes from (blank for other columns)."""
    if not col.startswith("gen_"):
        return ""
    code = col.removeprefix("gen_").removesuffix("_mw")
    if code in INTERCONNECTORS:
        return f"{INTERCONNECTOR_URL} ; sign: {NESO_SIGN_URL}"
    return FUEL_LIST_URL


def data_dictionary(columns) -> pd.DataFrame:
    return pd.DataFrame([(c, *describe(c), reference_url(c)) for c in columns],
                        columns=["column", "role", "source", "description", "reference"])


def _describe_weather(col: str) -> tuple[str, str, str]:
    # stems: temp_c, wind100m_ms, ghi_wm2 (two-part names)
    for s, desc in [("temp_c", "2 m temperature, degC"), ("wind100m_ms", "100 m wind speed, m/s"),
                    ("ghi_wm2", "Shortwave (global horizontal) radiation, W/m2")]:
        if col.startswith(f"fc_{s}_"):
            loc = col.removeprefix(f"fc_{s}_")
            return ("forecast", f"Open-Meteo Previous Runs ({src.WEATHER_LEAD})", f"{desc} at {loc}")
    raise KeyError(f"no description for column {col!r}")


def build(start: date, days: int = 7) -> pd.DataFrame:
    last = start + timedelta(days=days - 1)
    if last > testlock.development_end():
        testlock.authorise(f"week build to {last}")
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = start.isoformat()

    pulls = {
        "elexon_mid": src.elexon_mid(start, days),
        "elexon_disebsp": src.elexon_system_prices(start, days),
        "elexon_fuelhh": src.elexon_fuelhh(start, days),
        "neso_demand_actual": src.neso_demand_actual(start, days),
        "neso_demand_forecast_da": src.neso_demand_forecast_da(start, days),
        "neso_embedded_forecast": src.neso_embedded_forecast(start, days),
    }
    wind_hourly = src.elexon_wind_forecast(start, days)
    daily = {
        "elexon_ocnmfd": src.elexon_daily_operating_forecast(
            start, days, "OCNMFD", "surplus", "fc_surplus_daily_mw"),
        "elexon_ocnmfd2": src.elexon_daily_operating_forecast(
            start, days, "OCNMFD2", "margin", "fc_margin_daily_mw"),
        "govuk_bank_holidays": src.uk_bank_holidays(start, days),
    }
    sap = src.gas_sap(start, days)
    weather_hourly = src.open_meteo_previous_runs(start, days)
    for name, part in {**daily, "elexon_windfor": wind_hourly, "nationalgas_sap": sap}.items():
        part.to_parquet(RAW / f"{name}_{tag}.parquet", index=False)
    for name, df in pulls.items():
        df.to_parquet(RAW / f"{name}_{tag}.parquet", index=False)
    weather_hourly.to_parquet(RAW / f"openmeteo_{src.WEATHER_LEAD}_{tag}.parquet", index=False)

    grid = week_grid(start, days)
    df = grid.copy()
    for name, part in pulls.items():
        dup = part.duplicated(KEY).sum()
        if dup:
            raise ValueError(f"{name}: {dup} duplicate (date, SP) rows")
        df = df.merge(part, on=KEY, how="left")

    # Check our SP->UTC calendar against Elexon's own startTime.
    mism = (df["elexon_start_utc"].notna() & (df["elexon_start_utc"] != df["start_utc"])).sum()
    if mism:
        raise ValueError(f"{mism} periods where derived start_utc != Elexon startTime")
    df = df.drop(columns="elexon_start_utc")

    for part in daily.values():
        df = df.merge(part, on="settlement_date", how="left", validate="many_to_one")
    df["hour_start_utc"] = df["start_utc"].dt.floor("h")
    df = df.merge(wind_hourly, on="hour_start_utc", how="left", validate="many_to_one")
    df = df.drop(columns="hour_start_utc")

    # Realised SAP of the period's gas day (latest version) ...
    final = sap.sort_values("published_utc").groupby("gas_day")["sap_gbp_per_mwh_th"].last()
    df["gas_sap_gbp_per_mwh_th"] = src.gas_day(df["start_utc"]).map(final)
    # ... and the value actually available at the decision time.
    known = {d: src.sap_known_at(sap, decision_time_utc(d)) for d in df["settlement_date"].unique()}
    for col, field in [("known_gas_sap_gbp_per_mwh_th", "sap_gbp_per_mwh_th"),
                       ("known_gas_sap_gas_day", "gas_day"),
                       ("known_gas_sap_published_utc", "published_utc")]:
        df[col] = df["settlement_date"].map({d: row[field] for d, row in known.items()})
    df["known_gas_sap_published_utc"] = pd.to_datetime(df["known_gas_sap_published_utc"], utc=True)

    weather = src.hourly_to_half_hourly(weather_hourly, df["start_utc"])
    df = df.merge(weather, on="start_utc", how="left")

    df["decision_time_utc"] = pd.to_datetime(
        df["settlement_date"].map(decision_time_utc), utc=True)
    for c in ["fc_demand_issued_utc", "fc_embedded_issued_utc", "fc_wind_bm_issued_utc",
              "fc_surplus_daily_issued_utc", "fc_margin_daily_issued_utc",
              "known_gas_sap_published_utc"]:
        late = (df[c] > df["decision_time_utc"]).sum()
        if late:
            # Not fatal (we report it) but flagged loudly: such rows are not usable as features.
            print(f"WARNING: {late} rows where {c} is after the decision time")
    df["start_uk_local"] = df["start_utc"].dt.tz_convert(LONDON)

    front = ["start_utc", "start_uk_local", "settlement_date", "settlement_period",
             "decision_time_utc", "mid_price_gbp_per_mwh"]
    df = df[front + [c for c in df.columns if c not in front]]
    df.to_parquet(OUT / f"week_{tag}.parquet", index=False)
    df.to_csv(OUT / f"week_{tag}.csv", index=False)
    data_dictionary(df.columns).to_csv(OUT / f"week_{tag}_data_dictionary.csv", index=False)
    write_excel(df, OUT / f"week_{tag}.xlsx")
    return df


def write_excel(df: pd.DataFrame, path: Path) -> None:
    roles = {c: describe(c) for c in df.columns}
    x = df.copy()
    for c in x.columns:  # Excel cannot store tz-aware datetimes
        if isinstance(x[c].dtype, pd.DatetimeTZDtype):
            x[c] = x[c].dt.tz_localize(None)
    num = df.select_dtypes("number")
    corr = num.corr()["mid_price_gbp_per_mwh"].drop("mid_price_gbp_per_mwh").sort_values()
    corr_df = corr.rename("corr_with_mid_price").rename_axis("column").reset_index()
    corr_df["role"] = corr_df["column"].map(lambda c: roles[c][0])
    stats = num.describe().T.reset_index(names="column")
    stats["role"] = stats["column"].map(lambda c: roles[c][0])
    dic = data_dictionary(df.columns)

    fills = {"forecast": PatternFill("solid", fgColor="FFE699"),  # amber = forecast
             "target": PatternFill("solid", fgColor="9BC2E6"),    # blue  = target
             "actual": PatternFill("solid", fgColor="E2EFDA"),    # green = realised
             "lagged": PatternFill("solid", fgColor="D9C3E9"),    # purple = realised, known in time
             "calendar": PatternFill("solid", fgColor="F8CBAD"),  # peach  = known in advance
             "meta": PatternFill("solid", fgColor="EDEDED")}
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        x.to_excel(xw, sheet_name="week_halfhourly", index=False)
        dic.to_excel(xw, sheet_name="data_dictionary", index=False)
        corr_df.to_excel(xw, sheet_name="corr_with_price", index=False)
        stats.to_excel(xw, sheet_name="summary_stats", index=False)
        ws = xw.sheets["week_halfhourly"]
        ws.freeze_panes = "F2"
        for j, c in enumerate(df.columns, start=1):
            cell = ws.cell(row=1, column=j)
            cell.fill = fills[roles[c][0]]
            cell.font = Font(bold=True)
            ws.column_dimensions[get_column_letter(j)].width = max(12, min(28, len(c) + 2))
            if roles[c][0] == "forecast":  # shade the whole forecast column lightly
                light = PatternFill("solid", fgColor="FFF2CC")
                for i in range(2, len(df) + 2):
                    ws.cell(row=i, column=j).fill = light
        for name in ["data_dictionary", "corr_with_price", "summary_stats"]:
            sh = xw.sheets[name]
            hdr = [h.value for h in sh[1]]
            rcol = hdr.index("role") + 1
            for i in range(2, sh.max_row + 1):
                role = sh.cell(row=i, column=rcol).value
                sh.cell(row=i, column=1).fill = fills[role]
            sh.column_dimensions["A"].width = 30
        xw.sheets["data_dictionary"].column_dimensions["C"].width = 45
        xw.sheets["data_dictionary"].column_dimensions["D"].width = 100
        xw.sheets["data_dictionary"].column_dimensions["E"].width = 80
        xw.sheets["data_dictionary"].freeze_panes = "B2"
        for row in xw.sheets["data_dictionary"].iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")


def main() -> None:
    start = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2026, 11, 1)
    df = build(start)
    print(f"rows={len(df)} cols={df.shape[1]}")
    print("missing values per column (non-zero only):")
    na = df.isna().sum()
    print(na[na > 0].to_string() if (na > 0).any() else "  none")


if __name__ == "__main__":
    main()
