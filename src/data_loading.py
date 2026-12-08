"""Load the raw Rossmann CSV files with explicit data types.

Week 1 found that StateHoliday raised a mixed-type warning and Date was read
as text. Reading every file with a fixed dtype map removes both problems at
the point of ingestion.
"""
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_DTYPES = {
    # Numeric columns are read as float so that any missing value can be held
    # and handled explicitly by the cleaning step instead of crashing the load.
    "Store": "float64",
    "DayOfWeek": "float64",
    "Sales": "float64",
    "Customers": "float64",
    "Open": "float64",
    "Promo": "float64",
    "StateHoliday": "string",   # forces '0' and 0 into one text type
    "SchoolHoliday": "float64",
}

STORE_DTYPES = {
    "Store": "int32",
    "StoreType": "string",
    "Assortment": "string",
    "PromoInterval": "string",
}


def load_config(path=None):
    path = Path(path) if path else PROJECT_ROOT / "config" / "pipeline_config.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


REQUIRED_COLUMNS = {
    "train": ["Store", "DayOfWeek", "Date", "Sales", "Customers", "Open", "Promo", "StateHoliday", "SchoolHoliday"],
    "test": ["Id", "Store", "DayOfWeek", "Date", "Open", "Promo", "StateHoliday", "SchoolHoliday"],
    "store": ["Store", "StoreType", "Assortment", "CompetitionDistance", "CompetitionOpenSinceMonth",
              "CompetitionOpenSinceYear", "Promo2", "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"],
}


class SchemaError(ValueError):
    """Raised when an input file does not have the expected columns."""


def check_schema(df, name):
    missing = [c for c in REQUIRED_COLUMNS[name] if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}.csv is missing required column(s): {missing}")
    return True


def _read(path, dtypes):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}. Place the Rossmann CSVs in data/raw.")
    cols = pd.read_csv(path, nrows=0).columns
    use = {k: v for k, v in dtypes.items() if k in cols}
    parse = ["Date"] if "Date" in cols else None
    return pd.read_csv(path, dtype=use, parse_dates=parse)


def resolve(path_str):
    """Relative paths in the config are relative to the project root."""
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_raw(config=None):
    """Return (train, test, store) DataFrames from the raw data folder, schema-checked."""
    config = config or load_config()
    raw = resolve(config["raw_dir"])
    train = _read(raw / config["files"]["train"], TRAIN_DTYPES)
    store = _read(raw / config["files"]["store"], STORE_DTYPES)
    check_schema(train, "train")
    check_schema(store, "store")
    test_path = raw / config["files"]["test"]
    test = None
    if test_path.exists():
        test = _read(test_path, TRAIN_DTYPES)
        check_schema(test, "test")
    return train, test, store
