"""
QuantLens - Data Pipeline Module
Loads, filters, cleans, and validates OHLCV futures market data.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
START_DATE = "2022-01-01"
END_DATE   = "2025-12-31"

CSV_FILES = {
    "FFc1":  "FFc1.csv",
    "SRAc1": "SRAc1.csv",
}

RENAME_MAP = {
    "#RIC":                   "ric",
    "Alias Underlying RIC":   "alias",
    "Domain":                 "domain",
    "Date-Time":              "datetime",
    "GMT Offset":             "gmt_offset",
    "Type":                   "bar_type",
    "Open":                   "open",
    "High":                   "high",
    "Low":                    "low",
    "Last":                   "close",
    "Volume":                 "volume",
}


def load_raw(contract: str) -> pd.DataFrame:
    """Load a single CSV, apply column renames, return raw DataFrame."""
    filename = CSV_FILES.get(contract)
    if filename is None:
        raise ValueError(f"Unknown contract '{contract}'. Available: {list(CSV_FILES)}")
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(
        path,
        header=0,
        low_memory=False,
    )
    df.rename(columns=RENAME_MAP, inplace=True)
    df["contract"] = contract
    return df


def clean_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Parse datetimes, filter to 2022-2025, drop bad rows."""
    df = df.copy()

    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    df.dropna(subset=["datetime"], inplace=True)
    df.sort_values("datetime", inplace=True)

    mask = (df["datetime"] >= START_DATE) & (df["datetime"] <= END_DATE + " 23:59:59")
    df = df.loc[mask].copy()

    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.drop_duplicates(subset=["datetime", "contract"], keep="last", inplace=True)
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def load_contract(contract: str) -> pd.DataFrame:
    """Full load + clean pipeline for one contract."""
    raw = load_raw(contract)
    cleaned = clean_and_filter(raw)
    return cleaned


def load_all_contracts() -> Dict[str, pd.DataFrame]:
    """Load and clean all registered contracts."""
    result: Dict[str, pd.DataFrame] = {}
    for name in CSV_FILES:
        try:
            result[name] = load_contract(name)
        except Exception as exc:
            print(f"[data_loader] Failed to load {name}: {exc}")
    return result


def data_quality_report(dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Generate a per-contract data quality summary.
    Returns a DataFrame with one row per contract.
    """
    records = []
    for name, df in dfs.items():
        if df.empty:
            records.append({"contract": name, "row_count": 0})
            continue
        missing = df[["open", "high", "low", "close", "volume"]].isna().sum().to_dict()
        records.append({
            "contract":        name,
            "row_count":       len(df),
            "date_range_start": df["datetime"].min().strftime("%Y-%m-%d"),
            "date_range_end":   df["datetime"].max().strftime("%Y-%m-%d"),
            "missing_open":    missing["open"],
            "missing_high":    missing["high"],
            "missing_low":     missing["low"],
            "missing_close":   missing["close"],
            "missing_volume":  missing["volume"],
            "duplicate_count": df.duplicated(subset=["datetime"]).sum(),
            "ric":             df["ric"].iloc[0] if "ric" in df.columns else name,
        })
    return pd.DataFrame(records)
