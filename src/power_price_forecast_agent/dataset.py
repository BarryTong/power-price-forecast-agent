"""Join the long history into one grouped half-hourly modelling table.

Usage:  uv run python -m power_price_forecast_agent.dataset

Forecast columns hold the latest vintage published by the decision time of
their delivery day. Realised columns hold outturns and must only reach a model
as lags (see ``features.py``).
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

from . import history as hist
from . import sources as src
from .neso_time import demand_publish_to_utc, embedded_to_utc
from .timeutils import LONDON, UTC, decision_time_utc, week_grid

OUT = hist.ROOT / "data" / "processed"
NAME = "model_2024-01_2026-10"
KEY = ["settlement_date", "settlement_period"]

IRELAND = ["intirl", "intew", "intgrnl"]  # Moyle, East-West, Greenlink
OTHER_LINKS = ["intfr", "intifa2", "intelec", "intned", "intnem", "intnsl", "intvkl"]
GEN_GROUPS = {
    "gen_gas_mw": ["ccgt", "ocgt"],
    "gen_nuclear_mw": ["nuclear"],
    "gen_hydro_mw": ["npshyd"],
    "gen_pumped_storage_mw": ["ps"],
    "gen_other_mw": ["biomass", "coal", "oil", "other"],
}

# column -> (role, description)
COLUMNS: dict[str, tuple[str, str]] = {
    "start_utc": ("meta", "Settlement period start, UTC"),
    "settlement_date": ("meta", "GB settlement date (local day)"),
    "settlement_period": ("meta", "Settlement period 1..48 (46/50 on clock-change days)"),
    "decision_time_utc": ("meta", "Information cut-off for this delivery day: D-1 10:00 UK"),
    "mid_price_gbp_per_mwh": ("target", "Elexon MID (APXMIDP) price, GBP/MWh. Blank where no volume traded"),
    "mid_volume_mwh": ("actual", "Elexon MID (APXMIDP) traded volume, MWh"),
    "niv_mwh": ("actual", "Elexon DISEBSP Net Imbalance Volume, MWh (+ = system short)"),
    "demand_nd_mw": ("actual", "NESO National Demand outturn, MW"),
    "demand_tsd_mw": ("actual", "NESO Transmission System Demand outturn, MW"),
    "gen_wind_mw": ("actual", "Wind: Elexon FUELHH wind + NESO embedded wind estimate, MW"),
    "gen_solar_mw": ("actual", "Solar: NESO embedded solar estimate, MW"),
    "gen_gas_mw": ("actual", "Gas: FUELHH CCGT + OCGT, MW"),
    "gen_nuclear_mw": ("actual", "Nuclear: FUELHH, MW"),
    "gen_hydro_mw": ("actual", "Non-pumped-storage hydro: FUELHH NPSHYD, MW"),
    "gen_pumped_storage_mw": ("actual", "Pumped storage: FUELHH PS, MW (+ generating, - pumping)"),
    "gen_other_mw": ("actual", "FUELHH biomass + coal + oil + other, MW"),
    "ic_ireland_mw": ("actual", "Net flow on Moyle + East-West + Greenlink, MW (+ import into GB, - export)"),
    "ic_other_mw": ("actual", "Net flow on all other interconnectors (France x3, Netherlands, Belgium, Norway, Denmark), MW (+ import, - export)"),
    "fc_temp_c": ("forecast", "2 m temperature, degC, mean of 5 GB points (Open-Meteo GFS previous_day2)"),
    "fc_wind100m_ms": ("forecast", "100 m wind speed, m/s, mean of 5 GB points (Open-Meteo GFS previous_day2)"),
    "fc_ghi_wm2": ("forecast", "Shortwave radiation, W/m2, mean of 5 GB points (Open-Meteo GFS previous_day2)"),
    "fc_demand_nd_da_mw": ("forecast", "NESO day-ahead National Demand forecast, MW. If not published by the cut-off: see demand_fallback"),
    "fc_wind_bm_mw": ("forecast", "Elexon WINDFOR transmission wind forecast, MW"),
    "fc_embedded_wind_mw": ("forecast", "NESO embedded wind forecast, MW"),
    "fc_embedded_solar_mw": ("forecast", "NESO embedded solar forecast, MW"),
    "fc_surplus_daily_mw": ("forecast", "Elexon OCNMFD daily peak-period surplus forecast, MW"),
    "fc_margin_daily_mw": ("forecast", "Elexon OCNMFD2 daily peak-period margin forecast, MW"),
    "known_gas_sap_gbp_per_mwh_th": ("lagged", "Newest gas SAP published by the decision time, GBP per thermal MWh"),
    "is_holiday": ("calendar", "1 = bank holiday in England & Wales or Scotland"),
}


def _keyed(df: pd.DataFrame, date_col: str, sp_col: str) -> pd.DataFrame:
    df = df.copy()
    df["settlement_date"] = pd.to_datetime(df[date_col], format="mixed").dt.date
    df["settlement_period"] = df[sp_col].astype(int)
    return df


def _utc(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s, format="mixed")
    return t.dt.tz_localize(UTC) if t.dt.tz is None else t.dt.tz_convert(UTC)


def _cutoffs(days: pd.Series, table: dict[date, pd.Timestamp]) -> pd.Series:
    return pd.to_datetime(days.map(table), utc=True)


def latest_before_cutoff(df: pd.DataFrame, keys: list[str], cutoff: dict) -> pd.DataFrame:
    """Per key, the row with the newest ``issued_utc`` at or before the cut-off of
    its ``settlement_date``. Later publications are discarded."""
    ok = df[df["issued_utc"] <= _cutoffs(df["settlement_date"], cutoff)]
    return ok.sort_values("issued_utc").drop_duplicates(keys, keep="last").drop(columns="issued_utc")


def market() -> list[pd.DataFrame]:
    mid = _keyed(hist.load("mid"), "settlementDate", "settlementPeriod")
    mid["mid_price_gbp_per_mwh"] = mid["price"].where(mid["volume"] > 0)
    mid["mid_volume_mwh"] = mid["volume"]
    sp = _keyed(hist.load("system_prices"), "settlementDate", "settlementPeriod")
    sp["niv_mwh"] = sp["netImbalanceVolume"]

    dem = pd.concat([hist.load(f"demand_{y}") for y in (2024, 2025, 2026)], ignore_index=True)
    dem = _keyed(dem, "SETTLEMENT_DATE", "SETTLEMENT_PERIOD")
    dem = dem.drop_duplicates(KEY, keep="last").rename(columns={
        "ND": "demand_nd_mw", "TSD": "demand_tsd_mw",
        "EMBEDDED_WIND_GENERATION": "emb_wind", "EMBEDDED_SOLAR_GENERATION": "gen_solar_mw"})

    fuel = _keyed(hist.load("fuelhh"), "settlementDate", "settlementPeriod")
    wide = fuel.pivot_table(index=KEY, columns="fuelType", values="generation", aggfunc="last")
    wide.columns = [c.lower() for c in wide.columns]
    # In a few periods gas and nuclear both read exactly zero (as does every other
    # domestic fuel): a fault in the feed, so the whole period is blanked.
    wide.loc[(wide["ccgt"] == 0) & (wide["nuclear"] == 0)] = float("nan")
    unknown = set(wide.columns) - set(IRELAND + OTHER_LINKS + ["wind"] + sum(GEN_GROUPS.values(), []))
    unknown -= {"intele"}  # listed by Elexon but never carries data separately from INTELEC
    if unknown:
        raise ValueError(f"unmapped FUELHH fuel types: {unknown}")
    groups = {**GEN_GROUPS, "ic_ireland_mw": IRELAND, "ic_other_mw": OTHER_LINKS, "_wind": ["wind"]}
    gen = pd.DataFrame({name: wide.reindex(columns=cols).sum(axis=1, min_count=1)
                        for name, cols in groups.items()}).reset_index()
    return [mid[KEY + ["mid_price_gbp_per_mwh", "mid_volume_mwh"]], sp[KEY + ["niv_mwh"]],
            dem[KEY + ["demand_nd_mw", "demand_tsd_mw", "emb_wind", "gen_solar_mw"]], gen]


def demand_forecast(cutoff: dict) -> pd.DataFrame:
    df = _keyed(hist.load("demand_forecast_da"), "Date", "Settlement_Period")
    df["issued_utc"] = demand_publish_to_utc(df["Publish_Datetime"])  # see neso_time.py
    df["fc_demand_nd_da_mw"] = pd.to_numeric(df["Demand_Forecast"])
    df = df[df["settlement_date"].isin(cutoff)]
    return latest_before_cutoff(df[KEY + ["issued_utc", "fc_demand_nd_da_mw"]], KEY, cutoff)


def demand_fallback(df: pd.DataFrame) -> pd.Series:
    """Stand-in for a day-ahead demand forecast that is not out by the cut-off:
    the outturn a week earlier, moved by the change in embedded generation
    (National Demand is net of it). Uses only the D-7 outturn and day D's
    embedded forecasts."""
    week_ago = df[KEY + ["demand_nd_mw", "gen_solar_mw", "emb_wind"]].copy()
    week_ago["settlement_date"] = [d + timedelta(days=7) for d in week_ago["settlement_date"]]
    then = df[KEY].merge(week_ago, on=KEY, how="left", validate="one_to_one")
    underlying = then["demand_nd_mw"] + then["gen_solar_mw"] + then["emb_wind"]
    proxy = underlying.to_numpy() - (df["fc_embedded_wind_mw"] + df["fc_embedded_solar_mw"]).to_numpy()
    return pd.Series(proxy, index=df.index)


def embedded_forecast(cutoff: dict) -> pd.DataFrame:
    cols = {"EMBEDDED_WIND_FORECAST": "fc_embedded_wind_mw",
            "EMBEDDED_SOLAR_FORECAST": "fc_embedded_solar_mw"}
    raw = _keyed(hist.load("embedded"), "SETTLEMENT_DATE", "SETTLEMENT_PERIOD")
    raw = raw[raw["settlement_date"].isin(cutoff)].rename(columns=cols)
    raw["issued_utc"] = embedded_to_utc(raw["Forecast_Datetime"])  # see neso_time.py
    return latest_before_cutoff(raw[KEY + ["issued_utc", *cols.values()]], KEY, cutoff)


def wind_forecast(cutoff: dict) -> pd.DataFrame:
    df = hist.load("windfor")
    df["issued_utc"] = _utc(df["publishTime"])
    df["hour_start_utc"] = _utc(df["startTime"])
    df["settlement_date"] = df["hour_start_utc"].dt.tz_convert(LONDON).dt.date
    df = df[df["settlement_date"].isin(cutoff)].rename(columns={"generation": "fc_wind_bm_mw"})
    out = latest_before_cutoff(
        df[["settlement_date", "hour_start_utc", "issued_utc", "fc_wind_bm_mw"]],
        ["hour_start_utc"], cutoff)
    return out.drop(columns="settlement_date")


def daily_forecast(name: str, field: str, column: str, cutoff: dict) -> pd.DataFrame:
    df = hist.load(name)
    df["settlement_date"] = pd.to_datetime(df["forecastDate"]).dt.date
    df["issued_utc"] = _utc(df["publishTime"])
    df = df[df["settlement_date"].isin(cutoff)].rename(columns={field: column})
    return latest_before_cutoff(df[["settlement_date", "issued_utc", column]],
                                ["settlement_date"], cutoff)


def weather(start_utc: pd.Series) -> pd.DataFrame:
    hourly = hist.load("weather")
    mean = hourly[["time_utc"]].copy()
    for stem in src.WEATHER_VARS.values():
        cols = [f"fc_{stem}_{p}" for p in src.WEATHER_POINTS]
        mean[f"fc_{stem}"] = hourly[cols].mean(axis=1, skipna=False)
    out = src.hourly_to_half_hourly(mean, start_utc)
    # Do not let interpolation bridge real gaps in the archive.
    have = mean.set_index("time_utc").notna().reindex(out["start_utc"].dt.floor("h"))
    for c in ["fc_temp_c", "fc_wind100m_ms"]:
        out.loc[~have[c].to_numpy(dtype=bool), c] = float("nan")
    return out


def build(publication_delay: pd.Timedelta = pd.Timedelta(0)) -> pd.DataFrame:
    """``publication_delay`` treats every publication as that much later than its
    stamp says (used by the eval gate's timestamp sensitivity check)."""
    days = (hist.END - hist.START).days + 1
    df = week_grid(hist.START, days)
    decision = {d: pd.Timestamp(decision_time_utc(d)) for d in df["settlement_date"].unique()}
    cutoff = {d: t - publication_delay for d, t in decision.items()}

    for part in market() + [demand_forecast(cutoff), embedded_forecast(cutoff)]:
        df = df.merge(part, on=KEY, how="left", validate="one_to_one")
    df["fc_demand_nd_da_mw"] = df["fc_demand_nd_da_mw"].fillna(demand_fallback(df))
    df["gen_wind_mw"] = df.pop("_wind") + df.pop("emb_wind")

    df["hour_start_utc"] = df["start_utc"].dt.floor("h")
    df = df.merge(wind_forecast(cutoff), on="hour_start_utc", how="left", validate="many_to_one")
    df = df.drop(columns="hour_start_utc")
    for args in [("ocnmfd", "surplus", "fc_surplus_daily_mw"), ("ocnmfd2", "margin", "fc_margin_daily_mw")]:
        df = df.merge(daily_forecast(*args, cutoff), on="settlement_date", how="left",
                      validate="many_to_one")

    sap = hist.load("sap")
    sap["gas_day"] = pd.to_datetime(sap["gas_day"]).dt.date
    known = {d: src.sap_known_at(sap, c)["sap_gbp_per_mwh_th"] for d, c in cutoff.items()}
    df["known_gas_sap_gbp_per_mwh_th"] = df["settlement_date"].map(known)

    hol = hist.load("holidays")
    flags = hol.set_index(pd.to_datetime(hol.pop("settlement_date")).dt.date).max(axis=1)
    df["is_holiday"] = df["settlement_date"].map(flags).astype(int)

    df = df.merge(weather(df["start_utc"]), on="start_utc", how="left", validate="one_to_one")
    df["decision_time_utc"] = _cutoffs(df["settlement_date"], decision)
    return df[list(COLUMNS)]


def write(df: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dictionary = pd.DataFrame([(c, *COLUMNS[c]) for c in df.columns],
                              columns=["column", "role", "description"])
    dictionary["missing_rows"] = [int(df[c].isna().sum()) for c in df.columns]
    df.to_parquet(OUT / f"{NAME}.parquet", index=False)
    df.to_csv(OUT / f"{NAME}.csv", index=False)
    dictionary.to_csv(OUT / f"{NAME}_data_dictionary.csv", index=False)

    x = df.copy()
    for c in x.columns:  # Excel cannot store tz-aware datetimes
        if isinstance(x[c].dtype, pd.DatetimeTZDtype):
            x[c] = x[c].dt.tz_localize(None)
    monthly = df.groupby(pd.to_datetime(df["settlement_date"]).dt.strftime("%Y-%m"))[
        [c for c in df.columns if c.startswith(("mid_", "demand_", "gen_", "ic_", "fc_", "known_"))]
    ].mean().rename_axis("month").reset_index()
    fills = {"target": "9BC2E6", "actual": "E2EFDA", "forecast": "FFE699",
             "lagged": "D9C3E9", "calendar": "F8CBAD", "meta": "EDEDED"}
    with pd.ExcelWriter(OUT / f"{NAME}.xlsx", engine="openpyxl") as xw:
        x.to_excel(xw, sheet_name="halfhourly", index=False)
        dictionary.to_excel(xw, sheet_name="data_dictionary", index=False)
        monthly.to_excel(xw, sheet_name="monthly_means", index=False)
        ws = xw.sheets["halfhourly"]
        ws.freeze_panes = "E2"
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor=fills[COLUMNS[cell.value][0]])
            cell.font = Font(bold=True)
            ws.column_dimensions[cell.column_letter].width = max(14, len(cell.value) + 2)
        sheet = xw.sheets["data_dictionary"]
        for col, width in zip("ABCD", (32, 12, 100, 14)):
            sheet.column_dimensions[col].width = width
        for row in sheet.iter_rows(min_row=2):
            row[0].fill = PatternFill("solid", fgColor=fills[row[1].value])
            row[2].alignment = Alignment(wrap_text=True, vertical="top")


def main() -> None:
    df = build()
    write(df)
    print(f"rows={len(df)} cols={df.shape[1]}")
    na = df.isna().sum()
    print("missing values:\n" + na[na > 0].to_string())


if __name__ == "__main__":
    main()
