"""Unit tests for cleaning, features and validation. Run: python -m pytest -v"""
import numpy as np
import pandas as pd
import pytest

from src import data_cleaning as dc
from src.feature_engineering import FEATURES, build_features, time_split
from src.validation import check_clean_sales, rmspe


@pytest.fixture
def raw_sales():
    return pd.DataFrame({
        "Store": [1, 1, 1, 2, 2, 2],
        "DayOfWeek": [1, 2, 7, 1, 2, 2],
        "Date": ["2015-07-27", "2015-07-28", "2015-08-02", "2015-07-27", "2015-07-28", "2015-07-28"],
        "Sales": [5000.0, 0.0, 0.0, 7000.0, 6500.0, 6500.0],
        "Customers": [500.0, 0.0, 0.0, 700.0, 650.0, 650.0],
        "Open": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        "Promo": [1, 0, 0, 1, 0, 0],
        "StateHoliday": pd.array(["0", "0", "a", "0", "0", "0"], dtype="string"),
        "SchoolHoliday": [0, 0, 0, 1, 0, 0],
    })


@pytest.fixture
def raw_store():
    return pd.DataFrame({
        "Store": [1, 2], "StoreType": ["c", "a"], "Assortment": ["a", "c"],
        "CompetitionDistance": [1270.0, np.nan],
        "CompetitionOpenSinceMonth": [9.0, np.nan], "CompetitionOpenSinceYear": [2008.0, np.nan],
        "Promo2": [0, 1], "Promo2SinceWeek": [np.nan, 13.0], "Promo2SinceYear": [np.nan, 2010.0],
        "PromoInterval": [np.nan, "Jan,Apr,Jul,Oct"],
    })


def test_state_holiday_mixed_types_unified():
    df = pd.DataFrame({"StateHoliday": pd.array(["0", "0.0", "a", "b", "c"], dtype="string")})
    out = dc.standardise_state_holiday(df)
    assert set(out["StateHoliday"]) == {"0", "a", "b", "c"}


def test_state_holiday_rejects_unknown_code():
    df = pd.DataFrame({"StateHoliday": pd.array(["0", "x"], dtype="string")})
    with pytest.raises(ValueError):
        dc.standardise_state_holiday(df)


def test_missing_values_handled(raw_sales):
    raw_sales.loc[0, "DayOfWeek"] = np.nan        # recoverable from Date
    raw_sales.loc[3, "Sales"] = np.nan            # not recoverable -> row dropped
    log = []
    out = dc.handle_missing_values(dc.ensure_datetime(raw_sales), log)
    assert len(out) == 5
    assert out.loc[0, "DayOfWeek"] == 1           # 2015-07-27 is a Monday
    assert out["Store"].dtype == "int32"


def test_date_parsed(raw_sales):
    assert pd.api.types.is_datetime64_any_dtype(dc.ensure_datetime(raw_sales)["Date"])


def test_invalid_date_fails(raw_sales):
    raw_sales.loc[0, "Date"] = "2015-13-40"
    with pytest.raises(ValueError):
        dc.ensure_datetime(raw_sales)


def test_clean_sales_removes_closed_zero_and_duplicates(raw_sales):
    log = []
    out = dc.clean_sales(raw_sales, log)
    assert len(out) == 3                       # 6 - 1 duplicate - 1 closed - 1 open-zero
    assert (out["Sales"] > 0).all() and (out["Open"] == 1).all()
    assert not out.duplicated(["Store", "Date"]).any()
    assert {r["step"] for r in log} >= {"remove_closed_days", "remove_open_zero_sales"}


def test_clean_store_has_no_missing_and_flags_distance(raw_store):
    out = dc.clean_store(raw_store)
    assert not out.isna().any().any()
    assert out.loc[out.Store == 2, "CompetitionDistanceMissing"].item() == 1
    assert out.loc[out.Store == 1, "PromoInterval"].item() == "None"


def test_features_built_without_leakage(raw_sales, raw_store):
    feats = build_features(dc.clean_sales(raw_sales), dc.clean_store(raw_store))
    assert all(c in feats.columns for c in FEATURES)
    assert "Customers" not in FEATURES
    assert not feats[FEATURES].isna().any().any()
    # Store 2 has Promo2 with a Jul interval; July dates must be flagged
    assert feats.loc[feats.Store == 2, "IsPromo2Month"].eq(1).all()
    assert feats.loc[feats.Store == 1, "IsPromo2Month"].eq(0).all()


def test_merge_fails_on_unknown_store(raw_sales, raw_store):
    sales = dc.clean_sales(raw_sales)
    sales.loc[sales.index[0], "Store"] = 999
    with pytest.raises(ValueError):
        build_features(sales, dc.clean_store(raw_store))


def test_time_split_has_no_overlap(raw_sales, raw_store):
    feats = build_features(dc.clean_sales(raw_sales), dc.clean_store(raw_store))
    tr, va, cutoff = time_split(feats, validation_weeks=0)
    assert tr["Date"].max() <= cutoff < (va["Date"].min() if len(va) else cutoff + pd.Timedelta(days=1))


def test_validation_detects_bad_data(raw_sales):
    bad = dc.ensure_datetime(raw_sales)          # still contains closed and zero rows
    results = {name: ok for name, ok, _ in check_clean_sales(bad)}
    assert results["only_open_days"] is False
    assert results["sales_positive"] is False


def test_rmspe_known_value():
    assert rmspe([100, 200], [110, 180]) == pytest.approx(0.1)
    assert rmspe([0, 100], [50, 100]) == pytest.approx(0.0)   # zero actuals ignored


def test_store_level_features_use_training_window_only(raw_sales, raw_store):
    from src.baseline_model import add_store_level_features
    feats = build_features(dc.clean_sales(raw_sales), dc.clean_store(raw_store))
    train, valid = feats.iloc[:1], feats.iloc[1:].copy()
    valid["Sales"] = 1_000_000.0                  # if validation sales leaked, means would jump
    tr, va = add_store_level_features(train, valid)
    assert not va[["StoreMeanSales", "StorePromoMean", "StoreDowMean"]].isna().any().any()
    assert va["StoreMeanSales"].max() < 1_000_000   # unseen store 2 falls back to the training mean
