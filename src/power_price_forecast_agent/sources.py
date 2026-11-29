"""Raw data pulls: Elexon Insights, NESO, National Gas, gov.uk, Open-Meteo Previous Runs.

Every function returns a DataFrame keyed by (settlement_date, settlement_period)
or by ``start_utc`` (tz-aware UTC), with units in column names.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from io import StringIO

import pandas as pd
import requests

from .neso_time import demand_publish_to_utc, embedded_to_utc
from .timeutils import LONDON, UTC, decision_time_utc, sp_start_utc

ELEXON = "https://data.elexon.co.uk/bmrs/api/v1"
NESO_SQL = "https://api.neso.energy/api/3/action/datastore_search_sql"
OPEN_METEO = "https://previous-runs-api.open-meteo.com/v1/forecast"

# NESO resource ids (CKAN datastore)
NESO_HISTORIC_DEMAND_2026 = "8a4a771c-3929-4e56-93ad-cdf13219dea5"
NESO_DA_DEMAND_FORECAST_HH = "08e41551-80f8-4e28-a416-ea473a695db9"  # day-ahead, half-hourly
NESO_EMBEDDED_FORECAST_2026 = "31861619-0b86-47ba-bac2-d008a760af54"

NATIONAL_GAS = "https://data.nationalgas.com/api/find-gas-data-download"
NATIONAL_GAS_SAP_ID = "PUBOB603"  # "SAP, Actual Day", p/kWh
BANK_HOLIDAYS = "https://www.gov.uk/bank-holidays.json"
HOLIDAY_DIVISIONS = {"england-and-wales": "is_holiday_england_wales",
                     "scotland": "is_holiday_scotland"}

TIMEOUT_S = 60


def _get(url: str, params: dict | None = None) -> dict:
    r = requests.get(url, params=params, timeout=TIMEOUT_S)
    r.raise_for_status()
    return r.json()


def _days(start: date, days: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(days)]


# --------------------------------------------------------------------- Elexon
def elexon_mid(start: date, days: int) -> pd.DataFrame:
    """APXMIDP market index price (realised). One row per SP."""
    frm = sp_start_utc(start, 1)
    to = sp_start_utc(start + timedelta(days=days), 1) - timedelta(minutes=30)
    js = _get(
        f"{ELEXON}/datasets/MID",
        {"from": frm.isoformat(), "to": to.isoformat(), "dataProviders": "APXMIDP"},
    )
    df = pd.DataFrame(js["data"])
    df = df.rename(columns={"price": "mid_price_gbp_per_mwh", "volume": "mid_volume_mwh"})
    df["settlement_date"] = pd.to_datetime(df["settlementDate"]).dt.date
    df = df.rename(columns={"settlementPeriod": "settlement_period"})
    df["elexon_start_utc"] = pd.to_datetime(df["startTime"], utc=True)
    return df[["settlement_date", "settlement_period", "elexon_start_utc",
               "mid_price_gbp_per_mwh", "mid_volume_mwh"]]


def elexon_system_prices(start: date, days: int) -> pd.DataFrame:
    """DISEBSP imbalance (system) prices and net imbalance volume (realised, latest run)."""
    frames = []
    for d in _days(start, days):
        js = _get(f"{ELEXON}/balancing/settlement/system-prices/{d.isoformat()}")
        frames.append(pd.DataFrame(js["data"]))
    df = pd.concat(frames, ignore_index=True)
    df["settlement_date"] = pd.to_datetime(df["settlementDate"]).dt.date
    df = df.rename(columns={
        "settlementPeriod": "settlement_period",
        "systemSellPrice": "ssp_gbp_per_mwh",
        "systemBuyPrice": "sbp_gbp_per_mwh",
        "netImbalanceVolume": "niv_mwh",
        "priceDerivationCode": "imb_price_derivation_code",
    })
    return df[["settlement_date", "settlement_period", "ssp_gbp_per_mwh",
               "sbp_gbp_per_mwh", "niv_mwh", "imb_price_derivation_code"]]


def elexon_fuelhh(start: date, days: int) -> pd.DataFrame:
    """FUELHH half-hourly outturn generation by fuel type (MW, realised), wide format."""
    end = start + timedelta(days=days - 1)
    js = _get(
        f"{ELEXON}/datasets/FUELHH",
        {"settlementDateFrom": start.isoformat(), "settlementDateTo": end.isoformat()},
    )
    df = pd.DataFrame(js["data"])
    df["settlement_date"] = pd.to_datetime(df["settlementDate"]).dt.date
    wide = df.pivot_table(
        index=["settlementDate", "settlementPeriod"], columns="fuelType",
        values="generation", aggfunc="last",
    )
    wide.columns = [f"gen_{c.lower()}_mw" for c in wide.columns]
    wide = wide.reset_index().rename(columns={"settlementPeriod": "settlement_period"})
    wide["settlement_date"] = pd.to_datetime(wide.pop("settlementDate")).dt.date
    return wide


def elexon_wind_forecast(start: date, days: int) -> pd.DataFrame:
    """WINDFOR: for each delivery day, the publication current at the decision time.
    Hourly values (MW) keyed by ``hour_start_utc``."""
    frames = []
    for d in _days(start, days):
        cutoff = decision_time_utc(d)
        js = _get(f"{ELEXON}/forecast/generation/wind/history",
                  {"publishTime": cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")})
        df = pd.DataFrame(js["data"])
        df["fc_wind_bm_issued_utc"] = pd.to_datetime(df["publishTime"], utc=True)
        if (df["fc_wind_bm_issued_utc"] > cutoff).any():
            raise ValueError(f"WINDFOR for {d}: publication after the decision time")
        df["hour_start_utc"] = pd.to_datetime(df["startTime"], utc=True)
        first = sp_start_utc(d, 1)
        end = sp_start_utc(d + timedelta(days=1), 1)
        frames.append(df[(df["hour_start_utc"] >= first) & (df["hour_start_utc"] < end)])
    df = pd.concat(frames, ignore_index=True).rename(columns={"generation": "fc_wind_bm_mw"})
    return df[["hour_start_utc", "fc_wind_bm_mw", "fc_wind_bm_issued_utc"]]


def latest_daily_forecast(rows: pd.DataFrame, delivery_day: date, cutoff: datetime) -> pd.Series:
    """Newest publication at or before ``cutoff`` that covers ``delivery_day``."""
    published = pd.to_datetime(rows["publishTime"], utc=True)
    ok = rows[(rows["forecastDate"] == delivery_day.isoformat()) & (published <= cutoff)]
    if ok.empty:
        raise ValueError(f"no forecast for {delivery_day} published by {cutoff}")
    return ok.loc[published[ok.index].idxmax()]


def elexon_daily_operating_forecast(start: date, days: int, dataset: str,
                                    field: str, column: str) -> pd.DataFrame:
    """OCNMFD (surplus) / OCNMFD2 (margin): one value per delivery day, keyed by
    ``settlement_date``. These start at D+2 from publication, so the value for D
    normally comes from a run published on D-2."""
    out = []
    for d in _days(start, days):
        cutoff = decision_time_utc(d)
        js = _get(f"{ELEXON}/datasets/{dataset}", {
            "publishDateTimeFrom": (cutoff - timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "publishDateTimeTo": cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
        })
        row = latest_daily_forecast(pd.DataFrame(js["data"]), d, cutoff)
        out.append({"settlement_date": d, column: row[field],
                    column.removesuffix("_mw") + "_issued_utc": pd.Timestamp(row["publishTime"])})
    return pd.DataFrame(out)


# --------------------------------------------------------------- National Gas
def gas_sap(start: date, days: int, lookback_days: int = 10) -> pd.DataFrame:
    """Every published version of daily SAP for gas days around the window."""
    r = requests.get(NATIONAL_GAS, timeout=TIMEOUT_S, params={
        "applicableFor": "Y", "dateType": "GASDAY", "latestFlag": "N", "type": "CSV",
        "ids": NATIONAL_GAS_SAP_ID,
        "dateFrom": (start - timedelta(days=lookback_days)).isoformat(),
        "dateTo": (start + timedelta(days=days)).isoformat(),
    })
    r.raise_for_status()
    raw = pd.read_csv(StringIO(r.text))
    return pd.DataFrame({
        "gas_day": pd.to_datetime(raw["Applicable For"], format="%d/%m/%Y").dt.date,
        # "Applicable At" is taken to be UK local time.
        "published_utc": pd.to_datetime(raw["Applicable At"], format="%d/%m/%Y %H:%M:%S")
                           .dt.tz_localize(LONDON).dt.tz_convert(UTC),
        # p/kWh -> GBP per thermal MWh
        "sap_gbp_per_mwh_th": raw["Value"] * 10.0,
    })


def sap_known_at(sap: pd.DataFrame, cutoff: datetime) -> pd.Series:
    """Newest gas day published by ``cutoff``, in its newest version at that time."""
    ok = sap[sap["published_utc"] <= cutoff]
    if ok.empty:
        raise ValueError(f"no SAP published by {cutoff}")
    return ok.sort_values(["gas_day", "published_utc"]).iloc[-1]


def gas_day(start_utc: pd.Series) -> pd.Series:
    """Gas day (05:00 to 05:00 UK local) containing each period start."""
    wall = start_utc.dt.tz_convert(LONDON).dt.tz_localize(None)
    return (wall - pd.Timedelta(hours=5)).dt.date


# --------------------------------------------------------------------- gov.uk
def uk_bank_holidays(start: date, days: int) -> pd.DataFrame:
    """One row per day with a 0/1 flag per GB bank-holiday division."""
    js = _get(BANK_HOLIDAYS)
    wanted = _days(start, days)
    out = pd.DataFrame({"settlement_date": wanted})
    for division, column in HOLIDAY_DIVISIONS.items():
        dates = {date.fromisoformat(e["date"]) for e in js[division]["events"]}
        if wanted[0] < min(dates) or wanted[-1] > max(dates):
            raise ValueError(f"{division}: window outside the published holiday calendar")
        out[column] = [int(d in dates) for d in wanted]
    return out


# ----------------------------------------------------------------------- NESO
def _neso_sql(sql: str) -> pd.DataFrame:
    js = _get(NESO_SQL, {"sql": sql})
    return pd.DataFrame(js["result"]["records"])


def neso_demand_actual(start: date, days: int) -> pd.DataFrame:
    """Historic demand (outturn): ND, TSD and NESO's embedded wind/solar estimates (MW)."""
    end = start + timedelta(days=days - 1)
    df = _neso_sql(
        f'SELECT * FROM "{NESO_HISTORIC_DEMAND_2026}" '
        f"WHERE \"SETTLEMENT_DATE\" >= '{start}' AND \"SETTLEMENT_DATE\" <= '{end}'"
    )
    df["settlement_date"] = pd.to_datetime(df["SETTLEMENT_DATE"]).dt.date
    df = df.rename(columns={
        "SETTLEMENT_PERIOD": "settlement_period",
        "ND": "demand_nd_mw",
        "TSD": "demand_tsd_mw",
        "EMBEDDED_WIND_GENERATION": "embedded_wind_est_mw",
        "EMBEDDED_SOLAR_GENERATION": "embedded_solar_est_mw",
        "FORECAST_ACTUAL_INDICATOR": "demand_actual_indicator",
    })
    return df[["settlement_date", "settlement_period", "demand_nd_mw", "demand_tsd_mw",
               "embedded_wind_est_mw", "embedded_solar_est_mw", "demand_actual_indicator"]]


def neso_demand_forecast_da(start: date, days: int) -> pd.DataFrame:
    """NESO day-ahead half-hourly national demand forecast (MW) with its publish time."""
    end = start + timedelta(days=days - 1)
    df = _neso_sql(
        f'SELECT "Date","Settlement_Period","Demand_Forecast","Publish_Datetime" '
        f'FROM "{NESO_DA_DEMAND_FORECAST_HH}" '
        f"WHERE \"Date\" >= '{start}' AND \"Date\" <= '{end}'"
    )
    df["settlement_date"] = pd.to_datetime(df["Date"]).dt.date
    df["fc_demand_issued_utc"] = demand_publish_to_utc(df["Publish_Datetime"])  # see neso_time.py
    df = df.rename(columns={"Settlement_Period": "settlement_period",
                            "Demand_Forecast": "fc_demand_nd_da_mw"})
    return df[["settlement_date", "settlement_period", "fc_demand_nd_da_mw",
               "fc_demand_issued_utc"]]


def neso_embedded_forecast(start: date, days: int, lookback_h: int = 6) -> pd.DataFrame:
    """Embedded wind & solar forecast: latest hourly vintage issued at or before the
    decision time of each delivery day (see ``timeutils.decision_time_utc``)."""
    frames = []
    for d in _days(start, days):
        cutoff = decision_time_utc(d)
        lo = cutoff - timedelta(hours=lookback_h)
        hi = cutoff + timedelta(hours=1)  # stamps may be UK local; filtered after conversion
        fmt = "%Y-%m-%dT%H:%M:%S"
        df = _neso_sql(
            f'SELECT "SETTLEMENT_DATE","SETTLEMENT_PERIOD","EMBEDDED_WIND_FORECAST",'
            f'"EMBEDDED_SOLAR_FORECAST","Forecast_Datetime" '
            f'FROM "{NESO_EMBEDDED_FORECAST_2026}" '
            f"WHERE \"SETTLEMENT_DATE\" = '{d}T00:00:00' "
            f"AND \"Forecast_Datetime\" > '{lo.strftime(fmt)}' "
            f"AND \"Forecast_Datetime\" <= '{hi.strftime(fmt)}'"
        )
        frames.append(df[embedded_to_utc(df["Forecast_Datetime"]) <= cutoff])
    df = pd.concat(frames, ignore_index=True)
    df["fc_embedded_issued_utc"] = embedded_to_utc(df["Forecast_Datetime"])
    df["settlement_date"] = pd.to_datetime(df["SETTLEMENT_DATE"]).dt.date
    df = df.rename(columns={"SETTLEMENT_PERIOD": "settlement_period",
                            "EMBEDDED_WIND_FORECAST": "fc_embedded_wind_mw",
                            "EMBEDDED_SOLAR_FORECAST": "fc_embedded_solar_mw"})
    df = df.sort_values("fc_embedded_issued_utc").groupby(
        ["settlement_date", "settlement_period"], as_index=False).last()
    return df[["settlement_date", "settlement_period", "fc_embedded_wind_mw",
               "fc_embedded_solar_mw", "fc_embedded_issued_utc"]]


# ----------------------------------------------------------------- Open-Meteo
# Representative GB points: demand/temperature (cities), solar (south), wind (offshore/Scotland).
WEATHER_POINTS: dict[str, tuple[float, float]] = {
    "london": (51.51, -0.13),
    "manchester": (53.48, -2.24),
    "glasgow": (55.86, -4.25),
    "dogger_bank": (54.75, 1.90),
    "moray_firth": (58.20, -2.80),
}
WEATHER_VARS = {  # open-meteo name -> our column stem
    "temperature_2m": "temp_c",
    "wind_speed_100m": "wind100m_ms",
    "shortwave_radiation": "ghi_wm2",
}
# previous_day2 = the model run ~48 h before each target hour. For any hour of
# delivery day D this run was initialised on D-2 and is public before the
# D-1 10:00 UK decision time; previous_day1 would leak for afternoon hours.
WEATHER_LEAD = "previous_day2"


def open_meteo_previous_runs(start: date, days: int) -> pd.DataFrame:
    """Hourly forecast weather (UTC), vintage ``WEATHER_LEAD``, one column per point x var."""
    names = list(WEATHER_POINTS)
    lats = ",".join(str(WEATHER_POINTS[n][0]) for n in names)
    lons = ",".join(str(WEATHER_POINTS[n][1]) for n in names)
    js = requests.get(OPEN_METEO, timeout=TIMEOUT_S, params={
        "latitude": lats, "longitude": lons,
        "hourly": ",".join(f"{v}_{WEATHER_LEAD}" for v in WEATHER_VARS),
        "start_date": (start - timedelta(days=1)).isoformat(),
        "end_date": (start + timedelta(days=days)).isoformat(),
        "timezone": "UTC", "wind_speed_unit": "ms",
    })
    js.raise_for_status()
    payload = js.json()
    out: pd.DataFrame | None = None
    for name, loc in zip(names, payload):
        h = loc["hourly"]
        df = pd.DataFrame({"time_utc": pd.to_datetime(h["time"]).tz_localize(UTC)})
        for v, stem in WEATHER_VARS.items():
            df[f"fc_{stem}_{name}"] = h[f"{v}_{WEATHER_LEAD}"]
        out = df if out is None else out.merge(df, on="time_utc")
    assert out is not None
    return out


def hourly_to_half_hourly(hourly: pd.DataFrame, sp_starts: pd.Series) -> pd.DataFrame:
    """Map hourly Open-Meteo values onto settlement periods (UTC starts).

    * Instantaneous variables (temperature, wind): linear interpolation at the
      period midpoint (start + 15 min).
    * ``shortwave_radiation`` is the mean over the *preceding* hour, so the
      value stamped at hour H covers [H-1h, H). A period starting at t takes the
      value stamped at ceil_to_hour(t + 30 min).
    """
    h = hourly.set_index("time_utc").sort_index()
    res = pd.DataFrame({"start_utc": sp_starts.reset_index(drop=True)})  # keep tz (not .values)
    mids = pd.DatetimeIndex(res["start_utc"] + pd.Timedelta(minutes=15))
    inst_cols = [c for c in h.columns if not c.startswith("fc_ghi_")]
    grid = h.index.union(mids)
    interp = h[inst_cols].reindex(grid).interpolate(method="time").reindex(mids)
    for c in inst_cols:
        res[c] = interp[c].to_numpy()
    rad_keys = (res["start_utc"] + pd.Timedelta(minutes=30)).dt.ceil("h")
    for c in [c for c in h.columns if c.startswith("fc_ghi_")]:
        res[c] = h[c].reindex(rad_keys).to_numpy()
    return res
