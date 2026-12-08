"""Data validation checks run after every pipeline stage.

Each check returns (name, passed, detail). The pipeline stops if any check
fails, so a bad file cannot silently reach the model.
"""
import pandas as pd


def rmspe(y_true, y_pred):
    """Root Mean Square Percentage Error (the Rossmann evaluation metric).

    Rows with zero actual sales are excluded, as in the original benchmark.
    """
    y_true = pd.Series(y_true).astype(float).reset_index(drop=True)
    y_pred = pd.Series(y_pred).astype(float).reset_index(drop=True)
    mask = y_true != 0
    return float((((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2).mean() ** 0.5)


def check_clean_sales(df):
    return [
        ("no_missing_values", not df.drop(columns=["Customers"], errors="ignore").isna().any().any(),
         f"{int(df.drop(columns=['Customers'], errors='ignore').isna().sum().sum())} missing cells (excl. Customers)"),
        ("date_is_datetime", pd.api.types.is_datetime64_any_dtype(df["Date"]), str(df["Date"].dtype)),
        ("state_holiday_codes", set(df["StateHoliday"].unique()) <= {"0", "a", "b", "c"},
         str(sorted(df["StateHoliday"].unique()))),
        ("unique_store_date", not df.duplicated(["Store", "Date"]).any(), "Store + Date is unique"),
        ("only_open_days", bool((df["Open"] == 1).all()), "Open == 1 for every row"),
        ("sales_positive", bool((df["Sales"] > 0).all()), f"min Sales = {df['Sales'].min():,.0f}"),
        ("store_id_range", bool(df["Store"].between(1, 1115).all()),
         f"{df['Store'].nunique()} stores"),
    ]


def check_clean_store(store, expected_stores=1115):
    return [
        ("store_rows", len(store) == expected_stores, f"{len(store)} rows (expected {expected_stores})"),
        ("store_no_missing", not store.isna().any().any(),
         f"{int(store.isna().sum().sum())} missing cells"),
        ("store_unique_id", store["Store"].is_unique, "Store is unique"),
    ]


def check_features(df, features, expected_rows=None):
    missing_cols = [c for c in features if c not in df.columns]
    return [
        ("feature_columns_present", not missing_cols, f"missing: {missing_cols}"),
        ("features_no_missing", not df[[c for c in features if c in df.columns]].isna().any().any(),
         "no NaN in model features"),
        ("no_customers_leakage", "Customers" not in features, "Customers excluded from features"),
        ("row_count_preserved", expected_rows is None or len(df) == expected_rows,
         f"{len(df):,} rows after merge (expected {expected_rows:,})" if expected_rows else f"{len(df):,} rows"),
    ]


def assert_all(checks, stage):
    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {stage}: {name} - {detail}")
    if failed:
        raise AssertionError(f"{len(failed)} validation check(s) failed at stage '{stage}'")
    return checks
