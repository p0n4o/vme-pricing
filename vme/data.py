"""Read and align the three originals while preserving every missing return."""

import csv
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

MARKETS = {
    "US": "U.S. equities", "UK": "U.K. equities", "EU": "Continental Europe",
    "JP": "Japan equities", "EQ": "Equity indices", "FX": "Currencies",
    "FI": "Fixed income", "CM": "Commodities",
}
EQUITY = ("US", "UK", "EU", "JP", "EQ")
NON_EQUITY = ("FX", "FI", "CM")
STYLES = ("VAL", "MOM")
PUBLICATION_SPLIT = pd.Period("2013-07", freq="M")

FACTOR_FILE = "Value-and-Momentum-Everywhere-Factors-Monthly.xlsx"
PORTFOLIO_FILE = "Value-and-Momentum-Everywhere-Portfolios-Monthly.xlsx"
MARKET_FILE = "Developed_3_Factors_CSV.zip"
PORTFOLIO_NAMES = {
    f"{style}{rank}_{market}": (
        f"{style}{rank}{market}" if market in EQUITY[:4]
        else f"{style}{rank}_VME_{'COM' if market == 'CM' else market}"
    )
    for market in MARKETS for style in STYLES for rank in (1, 2, 3)
}
LOCAL_SUFFIXES = {
    "US": "US90", "UK": "UK90", "EU": "ROE90", "JP": "JP90",
    "EQ": "EQ", "FX": "FX", "FI": "FI", "CM": "COM",
}
FACTOR_NAMES = {"VAL": "VAL", "MOM": "MOM"} | {
    f"{style}_{market}": f"{style}LS_VME_{suffix}"
    for market, suffix in LOCAL_SUFFIXES.items() for style in STYLES
}


def month(value):
    if isinstance(value, (datetime, date)):
        return pd.Period(value, freq="M")
    if isinstance(value, str) and re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", value.strip()):
        return pd.Period(datetime.strptime(value.strip(), "%m/%d/%Y"), freq="M")
    return None


def check_panel(frame, name):
    if frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name}: expected nonempty, unique, increasing monthly dates")
    expected = pd.period_range(frame.index[0], frame.index[-1], freq="M")
    if not frame.index.equals(expected):
        raise ValueError(f"{name}: dates missing inside time series")
    observed = frame.to_numpy()
    if np.isinf(observed).any():
        raise ValueError(f"{name}: infinite return in source data")


def read_aqr(path, sheet, names):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(workbook[sheet].values)
        header = next(
            (r for r in rows if isinstance(r[0], str) and r[0].strip().upper() == "DATE"),
            None,
        )
        if header is None:
            raise ValueError(f"{path.name}: DATE header missing")
        missing_headers = set(names.values()) - set(header)
        if missing_headers:
            raise ValueError(f"{path.name}: missing columns {sorted(missing_headers)}")
        positions = [header.index(name) for name in names.values()]
        dates, values = [], []
        for row in rows:
            period = month(row[0])
            if period is None:
                if row[0] not in (None, ""):
                    raise ValueError(f"{path.name}: unrecognized date {row[0]!r}")
                continue
            dates.append(period)
            values.append([np.nan if row[i] in (None, "") else float(row[i]) for i in positions])
    finally:
        workbook.close()
    frame = pd.DataFrame(values, index=pd.PeriodIndex(dates, freq="M", name="month"), columns=list(names))
    check_panel(frame, path.name)
    return frame


def read_french(path):
    with ZipFile(path) as archive:
        name, = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        lines = archive.read(name).decode("utf-8-sig").splitlines()
    rows = ([cell.strip() for cell in row] for row in csv.reader(lines))
    header = next(row for row in rows if "Mkt-RF" in row)
    dates, values = [], []
    for row in rows:
        if not row or not re.fullmatch(r"\d{6}", row[0]):
            break
        dates.append(f"{row[0][:4]}-{row[0][4:]}")
        value = float(row[header.index("Mkt-RF")])
        values.append(np.nan if value == -99.99 else value / 100)
    frame = pd.DataFrame({"MKT": values}, index=pd.PeriodIndex(dates, freq="M", name="month"))
    check_panel(frame, path.name)
    return frame


def load_panel(directory: Path):
    inputs = {
        FACTOR_FILE: read_aqr(directory / FACTOR_FILE, "VME Factors", FACTOR_NAMES),
        PORTFOLIO_FILE: read_aqr(directory / PORTFOLIO_FILE, "VME Portfolios", PORTFOLIO_NAMES),
        MARKET_FILE: read_french(directory / MARKET_FILE),
    }
    availability, files = [], {}
    for name, frame in inputs.items():
        files[name] = {
            "sha256": sha256((directory / name).read_bytes()).hexdigest(),
            "first_file_month": str(frame.index[0]), "last_file_month": str(frame.index[-1]),
        }
        for column, series in frame.items():
            availability.append({
                "file": name, "series": column,
                "first_valid": str(series.first_valid_index()),
                "last_valid": str(series.last_valid_index()),
                "observed_months": int(series.count()),
            })
    panel = pd.concat(list(inputs.values()), axis=1, join="inner").dropna()
    check_panel(panel, "balanced estimation panel")
    return panel, pd.DataFrame(availability), files


def portfolio_columns(markets):
    return [name for name in PORTFOLIO_NAMES if name.split("_")[1] in markets]
