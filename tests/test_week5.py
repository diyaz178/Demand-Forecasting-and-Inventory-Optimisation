"""Unit tests for the Week 5 refinements (model, inventory, errors)."""
import numpy as np
import pandas as pd
import pytest

from src.inventory import inventory_plan, stores_without_forecast, z_value
from src.model import recent_features


def _history():
    dates = pd.date_range("2015-01-01", periods=120, freq="D")
    return pd.DataFrame({"Store": 1, "Date": dates, "Sales": np.arange(120, dtype=float) + 1000,
                         "DayOfWeek": dates.dayofweek + 1, "Promo": 0, "Month": dates.month,
                         "StoreMeanSales": 1060.0})


def test_recent_features_ignore_sales_after_origin():
    h = _history()
    origin = pd.Timestamp("2015-03-01")
    rows = h[h["Date"] > origin].head(5).copy()
    out = recent_features(h, rows, origin)
    expected = h[(h["Date"] <= origin) & (h["Date"] > origin - pd.Timedelta(weeks=4))]["Sales"].mean()
    assert out["Recent4w"].iloc[0] == pytest.approx(expected)
    h_changed = h.copy()
    h_changed.loc[h_changed["Date"] > origin, "Sales"] = 1e9          # future sales must not matter
    assert recent_features(h_changed, rows, origin)["Recent4w"].iloc[0] == pytest.approx(expected)


def test_recent_features_fill_unknown_store():
    h = _history()
    rows = pd.DataFrame({"Store": [99], "Date": [pd.Timestamp("2015-04-01")], "DayOfWeek": [3], "Promo": [0],
                         "Month": [4], "StoreMeanSales": [500.0]})
    out = recent_features(h, rows, pd.Timestamp("2015-03-31"))
    assert out["Recent4w"].iloc[0] == 500.0 and out["StoreMonthIndex"].iloc[0] == 1.0


def test_z_value_and_bad_service_level():
    assert z_value(0.95) == pytest.approx(1.645, abs=1e-3)
    with pytest.raises(ValueError):
        z_value(1.2)


def test_inventory_formula_hand_worked():
    fc = pd.DataFrame({"Store": [1] * 7, "Date": pd.date_range("2015-08-01", periods=7),
                       "Open": [1, 1, 1, 1, 1, 1, 0], "Forecast": [100.0] * 6 + [0.0]})
    errs = pd.DataFrame({"Store": [1, 1, 1, 1], "Sales": [110.0, 90.0, 110.0, 90.0], "pred": [100.0] * 4})
    plan = inventory_plan(fc, errs, lead_time_days=4, service_level=0.95).iloc[0]
    sigma = np.std([10, -10, 10, -10], ddof=1)
    assert plan["AvgDailyForecast"] == 100.0 and plan["ForecastDays"] == 6
    assert plan["SafetyStock"] == pytest.approx(round(1.6449 * sigma * 2, 2), abs=0.05)
    assert plan["ReorderPoint"] == pytest.approx(400 + plan["SafetyStock"], abs=0.01)


def test_inventory_rejects_bad_lead_time():
    with pytest.raises(ValueError):
        inventory_plan(pd.DataFrame(columns=["Store", "Open", "Forecast"]), pd.DataFrame(columns=["Store", "Sales", "pred"]), 0)


def test_stores_without_forecast():
    out = stores_without_forecast(pd.DataFrame({"Store": [1, 2, 3]}), pd.DataFrame({"Store": [1, 3]}))
    assert out["Store"].tolist() == [2]
