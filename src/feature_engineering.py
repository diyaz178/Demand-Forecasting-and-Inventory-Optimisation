"""Feature pipeline: merge store data, add calendar, competition and promo features.

Customers is dropped from the model features because it is not available in
test.csv (it is only known after the day has happened), so using it would
leak future information into the forecast.
"""
import numpy as np
import pandas as pd

MONTH_ABBR = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul",
              8: "Aug", 9: "Sept", 10: "Oct", 11: "Nov", 12: "Dec"}

FEATURES = [
    "Store", "DayOfWeek", "Promo", "SchoolHoliday", "StateHoliday_code",
    "StoreType_code", "Assortment_code", "CompetitionDistance", "CompetitionDistanceMissing",
    "CompetitionOpenMonths", "Promo2", "Promo2Weeks", "IsPromo2Month",
    "Year", "Month", "Day", "WeekOfYear", "IsWeekend", "IsMonthStart", "IsMonthEnd",
]

TARGET = "Sales"


def merge_store(sales, store):
    merged = sales.merge(store, on="Store", how="left", validate="many_to_one")
    if merged["StoreType"].isna().any():
        raise ValueError("Some sales rows have no matching store record")
    return merged


def add_calendar_features(df):
    df = df.copy()
    d = df["Date"].dt
    df["Year"] = d.year.astype("int16")
    df["Month"] = d.month.astype("int8")
    df["Day"] = d.day.astype("int8")
    df["WeekOfYear"] = d.isocalendar().week.astype("int8").values
    df["IsWeekend"] = (df["DayOfWeek"] >= 6).astype("int8")
    df["IsMonthStart"] = d.is_month_start.astype("int8")
    df["IsMonthEnd"] = d.is_month_end.astype("int8")
    return df


def add_competition_features(df):
    df = df.copy()
    known = df["CompetitionOpenSinceYear"] > 0
    months = (12 * (df["Year"] - df["CompetitionOpenSinceYear"])
              + (df["Month"] - df["CompetitionOpenSinceMonth"]))
    df["CompetitionOpenMonths"] = np.where(known, months.clip(lower=0), 0).astype("int16")
    return df


def add_promo2_features(df):
    df = df.copy()
    active = df["Promo2"] == 1
    weeks = 52 * (df["Year"] - df["Promo2SinceYear"]) + (df["WeekOfYear"] - df["Promo2SinceWeek"])
    df["Promo2Weeks"] = np.where(active, weeks.clip(lower=0), 0).astype("int16")
    month_abbr = df["Month"].map(MONTH_ABBR)
    in_interval = [m in str(p).split(",") for m, p in zip(month_abbr, df["PromoInterval"])]
    df["IsPromo2Month"] = (active & pd.Series(in_interval, index=df.index)).astype("int8")
    return df


def encode_categories(df):
    df = df.copy()
    df["StateHoliday_code"] = df["StateHoliday"].map({"0": 0, "a": 1, "b": 2, "c": 3}).astype("int8")
    df["StoreType_code"] = df["StoreType"].map({"a": 0, "b": 1, "c": 2, "d": 3}).astype("int8")
    df["Assortment_code"] = df["Assortment"].map({"a": 0, "b": 1, "c": 2}).astype("int8")
    return df


def build_features(sales, store):
    df = merge_store(sales, store)
    df = add_calendar_features(df)
    df = add_competition_features(df)
    df = add_promo2_features(df)
    df = encode_categories(df)
    return df


def time_split(df, validation_weeks=6):
    """Hold out the last N weeks as validation, matching the 6-week forecast horizon."""
    cutoff = df["Date"].max() - pd.Timedelta(weeks=validation_weeks)
    train = df[df["Date"] <= cutoff]
    valid = df[df["Date"] > cutoff]
    return train, valid, cutoff
