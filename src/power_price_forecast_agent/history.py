"""Bulk download of the long history, one cached file per source.

Usage:  uv run python -m power_price_forecast_agent.history

Delete a file in data/raw/history/ to pull that source again.

No row for a delivery date after ``END`` is ever saved there (``trim``). With an
``END`` beyond the development period, files go to data/locked/history/ instead
and need the test-data unlock (see testlock.py).
"""

from __future__ import annotations

import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import sources as src
from . import testlock
from .timeutils import UTC

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "data" / "raw" / "history"

START = date(2024, 1, 1)
END = date(2026, 10, 31)

NESO_DUMP = "https://api.neso.energy/dataset"
NESO_FILES = {
    "demand_2024": f"{NESO_DUMP}/8f2fe0af-871c-488d-8bad-960426f24601/resource/f6d02c0f-957b-48cb-82ee-09003f2ba759/download/demanddata_2024.csv",
    "demand_2025": f"{NESO_DUMP}/8f2fe0af-871c-488d-8bad-960426f24601/resource/b2bde559-3455-4021-b179-dfe60c0337b0/download/demanddata_2025.csv",
    "demand_2026": f"{NESO_DUMP}/8f2fe0af-871c-488d-8bad-960426f24601/resource/8a4a771c-3929-4e56-93ad-cdf13219dea5/download/demanddataupdate_2026.csv",
    "demand_forecast_da": f"{NESO_DUMP}/5281b494-5566-42dd-bf1a-9ce38642fabf/resource/08e41551-80f8-4e28-a416-ea473a695db9/download/1b-incentive.csv",
}
# The embedded forecast archives run to hundreds of MB each, so they are queried
# server-side for just the vintages around the decision time.
EMBEDDED_ARCHIVES = {
    2023: "26c9ef64-ce43-4e22-b984-ef013636aacb",
    2024: "06abd00a-ef6b-488b-9b6d-5e08fdc0c890",
    2025: "fc13df13-2dad-4a1c-b9e3-4569efba4955",
    2026: src.NESO_EMBEDDED_FORECAST_2026,
}
# One weather model for the whole period, so train and test see the same thing.
# GFS is the only one tried with all three variables from early 2024.
WEATHER_MODEL = "gfs_seamless"


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=6, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=8))
    return s


SESSION = _session()


def _json(url: str, params: dict | None = None):
    r = SESSION.get(url, params=params, timeout=600)
    r.raise_for_status()
    return r.json()


def _months(start: date, end: date) -> list[tuple[date, date]]:
    out, a = [], start
    while a <= end:
        nxt = (a.replace(day=1) + timedelta(days=32)).replace(day=1)
        out.append((a, min(nxt - timedelta(days=1), end)))
        a = nxt
    return out


def _stream(dataset: str, start: date, end: date, params) -> pd.DataFrame:
    rows: list = []
    for a, b in _months(start, end):
        rows += _json(f"{src.ELEXON}/datasets/{dataset}/stream", params(a, b))
    return pd.DataFrame(rows)


def mid() -> pd.DataFrame:
    df = _stream("MID", START, END, lambda a, b: {
        "from": f"{a - timedelta(days=1)}T23:00Z", "to": f"{b}T23:30Z", "dataProviders": "APXMIDP"})
    return df.drop_duplicates(["settlementDate", "settlementPeriod"])


def fuelhh() -> pd.DataFrame:
    df = _stream("FUELHH", START, END, lambda a, b: {
        "settlementDateFrom": a.isoformat(), "settlementDateTo": b.isoformat()})
    return df.drop_duplicates(["settlementDate", "settlementPeriod", "fuelType"], keep="last")


def published(dataset: str) -> pd.DataFrame:
    """Every publication of a forecast dataset, from a little before START."""
    df = _stream(dataset, START - timedelta(days=7), END, lambda a, b: {
        "publishDateTimeFrom": f"{a}T00:00Z", "publishDateTimeTo": f"{b + timedelta(days=1)}T00:00Z"})
    return df.drop_duplicates()


def system_prices() -> pd.DataFrame:
    days = [d.date() for d in pd.date_range(START, END)]

    def one(d: date) -> list:
        return _json(f"{src.ELEXON}/balancing/settlement/system-prices/{d}")["data"]

    with ThreadPoolExecutor(6) as pool:
        return pd.DataFrame([row for rows in pool.map(one, days) for row in rows])


def neso_file(name: str) -> pd.DataFrame:
    # The full file is held only in a temporary directory: it can run past END.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{name}.csv"
        with SESSION.get(NESO_FILES[name], stream=True, timeout=600) as r:
            r.raise_for_status()
            with path.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return df.astype({c: "string" for c in df.select_dtypes(["object", "str"]).columns})


def embedded() -> pd.DataFrame:
    """Embedded wind & solar vintages issued 14-21 h before each settlement date.
    The decision time (D-1 10:00 UK) is 14 or 15 h before it."""
    frames = []
    for a, b in _months(START, END):
        # January's first days were forecast in the previous year's archive.
        years = [a.year - 1, a.year] if a.month == 1 else [a.year]
        for year in years:
            sql = (
                'SELECT "SETTLEMENT_DATE","SETTLEMENT_PERIOD","EMBEDDED_WIND_FORECAST",'
                '"EMBEDDED_SOLAR_FORECAST","Forecast_Datetime" '
                f'FROM "{EMBEDDED_ARCHIVES[year]}" '
                f"WHERE \"SETTLEMENT_DATE\" >= '{a}' AND \"SETTLEMENT_DATE\" <= '{b}' "
                'AND "Forecast_Datetime" > "SETTLEMENT_DATE" - interval \'21 hours\' '
                'AND "Forecast_Datetime" <= "SETTLEMENT_DATE" - interval \'14 hours\''
            )
            result = _json(src.NESO_SQL, {"sql": sql})["result"]
            if result.get("records_truncated"):
                raise ValueError(f"embedded {a:%Y-%m}: query result truncated")
            frames.append(pd.DataFrame(result["records"]))
        print(f"  embedded {a:%Y-%m}: {len(frames[-1])} rows", flush=True)
        time.sleep(5)  # be gentle with NESO's datastore
    cols = ["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "EMBEDDED_WIND_FORECAST",
            "EMBEDDED_SOLAR_FORECAST", "Forecast_Datetime"]
    return pd.concat([f[cols] for f in frames if len(f)], ignore_index=True).drop_duplicates()


def sap() -> pd.DataFrame:
    return src.gas_sap(START, (END - START).days, lookback_days=31)


def holidays() -> pd.DataFrame:
    return src.uk_bank_holidays(START, (END - START).days + 1)


def weather() -> pd.DataFrame:
    """Hourly ``previous_day2`` forecasts at every point (same lead as the week build)."""
    lead, names = src.WEATHER_LEAD, list(src.WEATHER_POINTS)
    payload = _json(src.OPEN_METEO, {
        "latitude": ",".join(str(src.WEATHER_POINTS[n][0]) for n in names),
        "longitude": ",".join(str(src.WEATHER_POINTS[n][1]) for n in names),
        "hourly": ",".join(f"{v}_{lead}" for v in src.WEATHER_VARS),
        "start_date": (START - timedelta(days=1)).isoformat(),
        "end_date": (END + timedelta(days=1)).isoformat(),
        "timezone": "UTC", "wind_speed_unit": "ms", "models": WEATHER_MODEL,
    })
    out = None
    for name, loc in zip(names, payload):
        h = loc["hourly"]
        df = pd.DataFrame({"time_utc": pd.to_datetime(h["time"]).tz_localize(UTC)})
        for v, stem in src.WEATHER_VARS.items():
            df[f"fc_{stem}_{name}"] = pd.to_numeric(h[f"{v}_{lead}"])
        out = df if out is None else out.merge(df, on="time_utc")
    return out


PULLS = {
    "mid": mid,
    "fuelhh": fuelhh,
    "system_prices": system_prices,
    "windfor": lambda: published("WINDFOR"),
    "ocnmfd": lambda: published("OCNMFD"),
    "ocnmfd2": lambda: published("OCNMFD2"),
    **{name: (lambda n=name: neso_file(n)) for name in NESO_FILES},
    "embedded": embedded,
    "sap": sap,
    "holidays": holidays,
    "weather": weather,
}


# Column holding the date each row describes (not when it was published).
DATE_COLUMNS = {
    "mid": "settlementDate", "system_prices": "settlementDate", "fuelhh": "settlementDate",
    "demand_2024": "SETTLEMENT_DATE", "demand_2025": "SETTLEMENT_DATE",
    "demand_2026": "SETTLEMENT_DATE", "demand_forecast_da": "Date", "embedded": "SETTLEMENT_DATE",
    "ocnmfd": "forecastDate", "ocnmfd2": "forecastDate", "sap": "gas_day",
    "holidays": "settlement_date",
}


def trim(name: str, df: pd.DataFrame, end: date) -> pd.DataFrame:
    """Drop rows that describe anything after delivery date ``end``. NESO serves
    whole files, so this, not the request, is what enforces the cut-off."""
    if name == "weather":
        # The 23:30 half-hour of ``end`` is interpolated with the next midnight's forecast.
        keep = pd.to_datetime(df["time_utc"], utc=True) <= pd.Timestamp(end.isoformat(), tz="UTC") + pd.Timedelta("1D")
    elif name == "windfor":
        t = pd.to_datetime(df["startTime"], utc=True, format="mixed").dt.tz_convert("Europe/London")
        keep = t.dt.date <= end
    else:
        t = pd.to_datetime(df[DATE_COLUMNS[name]], format="mixed")
        keep = t.dt.strftime("%Y-%m-%d") <= end.isoformat()
    return df[keep].reset_index(drop=True)


def cache_dir() -> Path:
    return HIST if END <= testlock.development_end() else ROOT / "data" / "locked" / "history"


def load(name: str) -> pd.DataFrame:
    """Cached frame for ``name``, downloading it on first use."""
    path = cache_dir() / f"{name}.parquet"
    if END > testlock.development_end():
        testlock.authorise(f"download {name} to {END}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        df = PULLS[name]()
        if df.empty:
            raise ValueError(f"{name}: source returned no rows")
        trim(name, df, END).to_parquet(path, index=False)
    df = pd.read_parquet(path)
    if len(trim(name, df, END)) != len(df):
        raise ValueError(f"{path} holds rows after {END}: delete it or move it to data/locked/")
    return df


def main() -> None:
    for name in PULLS:
        df = load(name)
        print(f"{name:20s} {len(df):>9,d} rows", flush=True)


if __name__ == "__main__":
    main()
