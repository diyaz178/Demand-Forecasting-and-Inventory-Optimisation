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


def _read(path, dtypes):
    cols = pd.read_csv(path, nrows=0).columns
    use = {k: v for k, v in dtypes.items() if k in cols}
    parse = ["Date"] if "Date" in cols else None
    return pd.read_csv(path, dtype=use, parse_dates=parse)


def load_raw(config=None):
    """Return (train, test, store) DataFrames from data/raw."""
    config = config or load_config()
    raw = PROJECT_ROOT / config["raw_dir"]
    train = _read(raw / config["files"]["train"], TRAIN_DTYPES)
    store = _read(raw / config["files"]["store"], STORE_DTYPES)
    test_path = raw / config["files"]["test"]
    test = _read(test_path, TRAIN_DTYPES) if test_path.exists() else None
    return train, test, store
