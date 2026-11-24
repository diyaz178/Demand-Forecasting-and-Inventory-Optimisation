"""Data cleaning rules for the Rossmann sales and store tables.

Every rule is a small function so it can be unit tested, and every rule
records what it changed in a cleaning log (list of dicts) that is saved to
docs/week3/cleaning_log.csv as evidence.
"""
import pandas as pd

VALID_STATE_HOLIDAYS = {"0", "a", "b", "c"}


def _log(log, step, before, after, note):
    if log is not None:
        log.append({"step": step, "rows_before": before, "rows_after": after,
                    "rows_changed": before - after, "note": note})


def standardise_state_holiday(df, log=None):
    """Map mixed 0 / '0' / 'a' / 'b' / 'c' values to one text code."""
    df = df.copy()
    df["StateHoliday"] = df["StateHoliday"].astype("string").str.strip().replace({"0.0": "0"})
    bad = ~df["StateHoliday"].isin(VALID_STATE_HOLIDAYS)
    if bad.any():
        raise ValueError(f"Unexpected StateHoliday values: {sorted(df.loc[bad, 'StateHoliday'].unique())}")
    _log(log, "standardise_state_holiday", len(df), len(df),
         "Unified integer 0 and text '0'; allowed codes 0/a/b/c")
    return df


def ensure_datetime(df, log=None):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="raise")
    _log(log, "ensure_datetime", len(df), len(df), "Date parsed to datetime64")
    return df


CRITICAL = ["Store", "Date", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday"]
INT_COLS = {"Store": "int32", "DayOfWeek": "int8", "Open": "int8", "Promo": "int8", "SchoolHoliday": "int8"}


def handle_missing_values(df, log=None):
    """Derive what can be derived, drop what cannot.

    DayOfWeek is recomputed from Date (Monday = 1). Rows missing a field that
    cannot be recovered reliably (Store, Sales, Open, Promo, holiday flags)
    are removed and counted. Customers is not a model feature, so its gaps are
    left as they are.
    """
    df = df.copy()
    before = len(df)
    derived = int(df["DayOfWeek"].isna().sum())
    df["DayOfWeek"] = df["Date"].dt.dayofweek + 1
    _log(log, "derive_day_of_week", before, before, f"{derived} missing DayOfWeek values recomputed from Date")
    df = df.dropna(subset=CRITICAL)
    _log(log, "drop_missing_critical", before, len(df),
         f"{before - len(df)} rows missing Store/Sales/Open/Promo/holiday values removed")
    return df.astype(INT_COLS)


def drop_duplicate_store_days(df, log=None):
    before = len(df)
    df = df.drop_duplicates(subset=["Store", "Date"], keep="first")
    _log(log, "drop_duplicate_store_days", before, len(df), "One row per Store and Date")
    return df


def remove_closed_and_zero_sales(df, log=None):
    """Keep trading days only.

    Closed days (Open == 0) always have zero sales and are not forecast
    targets. Rows that are open with zero sales are treated as recording
    anomalies. Both are removed from the modelling set, but the closed days
    are counted in the log so the decision is visible.
    """
    before = len(df)
    closed = df["Open"] == 0
    open_zero = (df["Open"] == 1) & (df["Sales"] == 0)
    df = df.loc[~closed & ~open_zero].copy()
    _log(log, "remove_closed_days", before, before - int(closed.sum()),
         f"{int(closed.sum())} closed-store days removed")
    _log(log, "remove_open_zero_sales", before - int(closed.sum()), len(df),
         f"{int(open_zero.sum())} open days with zero sales removed")
    return df


def clean_store(store, log=None, distance_fill="median"):
    """Fill missing store attributes with documented, explainable rules."""
    store = store.copy()
    n = len(store)
    missing_dist = int(store["CompetitionDistance"].isna().sum())
    fill = store["CompetitionDistance"].median() if distance_fill == "median" else float(distance_fill)
    store["CompetitionDistanceMissing"] = store["CompetitionDistance"].isna().astype("int8")
    store["CompetitionDistance"] = store["CompetitionDistance"].fillna(fill)
    _log(log, "store_competition_distance", n, n,
         f"{missing_dist} missing values filled with {distance_fill} ({fill:.0f} m) and flagged")

    missing_since = int(store["CompetitionOpenSinceYear"].isna().sum())
    for col in ["CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]:
        store[col] = store[col].fillna(0).astype("int16")
    _log(log, "store_competition_open_since", n, n,
         f"{missing_since} unknown opening dates set to 0 (unknown)")

    # Promo2 fields are missing exactly where Promo2 == 0: not an error
    inactive = store["Promo2"] == 0
    for col in ["Promo2SinceWeek", "Promo2SinceYear"]:
        store[col] = store[col].fillna(0).astype("int16")
    store["PromoInterval"] = store["PromoInterval"].fillna("None")
    _log(log, "store_promo2_fields", n, n,
         f"{int(inactive.sum())} stores without Promo2 given 0 / 'None'")
    return store


def clean_sales(train, log=None):
    """Run all sales-table cleaning rules in order."""
    df = ensure_datetime(train, log)
    df = handle_missing_values(df, log)
    df = standardise_state_holiday(df, log)
    df = drop_duplicate_store_days(df, log)
    df = remove_closed_and_zero_sales(df, log)
    return df.sort_values(["Store", "Date"]).reset_index(drop=True)


def clean_test(test, log=None):
    """Prepare test.csv. Missing Open values are assumed open (1)."""
    df = ensure_datetime(test)
    df["StateHoliday"] = df["StateHoliday"].fillna("0")
    df = standardise_state_holiday(df)
    missing_open = int(df["Open"].isna().sum())
    df["Open"] = df["Open"].fillna(1).astype("int8")
    _log(log, "test_missing_open", len(df), len(df),
         f"{missing_open} missing Open values in test.csv set to 1 (open)")
    return df
