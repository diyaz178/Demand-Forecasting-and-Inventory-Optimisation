"""Inventory guidance from forecasts (CR-05).

Rossmann reports sales VALUE, not units, and has no stock or supplier data, so
these are stock levels in sales value under stated assumptions (set in
config/pipeline_config.json), not unit orders:

    safety stock  = z x sigma_daily_error x sqrt(lead time)
    reorder point = average daily forecast x lead time + safety stock

sigma_daily_error is each store's standard deviation of daily forecast error
in the validation period, so stores that are harder to forecast hold more
safety stock.
"""
from statistics import NormalDist

import numpy as np
import pandas as pd


def z_value(service_level):
    if not 0.5 <= service_level < 1:
        raise ValueError("service_level must be between 0.5 and 1 (e.g. 0.95)")
    return NormalDist().inv_cdf(service_level)


def inventory_plan(forecasts, valid_errors, lead_time_days=7, service_level=0.95):
    """forecasts: Store, Date, Open, Forecast. valid_errors: Store, Sales, pred (validation)."""
    if lead_time_days <= 0:
        raise ValueError("lead_time_days must be positive")
    z = z_value(service_level)
    open_days = forecasts[forecasts["Open"] == 1]
    plan = open_days.groupby("Store").agg(ForecastDays=("Forecast", "size"),
                                          Forecast6wTotal=("Forecast", "sum"),
                                          AvgDailyForecast=("Forecast", "mean")).reset_index()
    err = valid_errors.assign(err=valid_errors["Sales"] - valid_errors["pred"])
    sigma = err.groupby("Store")["err"].std().rename("SigmaDailyError")
    plan = plan.merge(sigma, left_on="Store", right_index=True, how="left")
    # a store with no validation history gets the median error of all stores
    plan["SigmaDailyError"] = plan["SigmaDailyError"].fillna(sigma.median() if len(sigma) else 0.0)
    plan["SafetyStock"] = z * plan["SigmaDailyError"] * np.sqrt(lead_time_days)
    plan["ReorderPoint"] = plan["AvgDailyForecast"] * lead_time_days + plan["SafetyStock"]
    plan["LeadTimeDays"] = lead_time_days
    plan["ServiceLevel"] = service_level
    return plan.round(2)


def stores_without_forecast(store_table, forecasts):
    missing = sorted(set(store_table["Store"]) - set(forecasts["Store"]))
    return pd.DataFrame({"Store": missing})
