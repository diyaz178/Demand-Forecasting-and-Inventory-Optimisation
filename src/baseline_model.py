"""Baseline forecasts evaluated on a time-based hold-out.

1. Naive median: median sales per Store x DayOfWeek x Promo from the training
   period. This is the benchmark any model must beat.
2. Random forest on the engineered features (log-transformed target), as the
   first machine-learning model.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .feature_engineering import FEATURES, TARGET
from .validation import rmspe

KEYS = ["Store", "DayOfWeek", "Promo"]


def naive_median(train, valid):
    table = train.groupby(KEYS)[TARGET].median().rename("pred").reset_index()
    out = valid[KEYS].merge(table, on=KEYS, how="left")
    fallback = train.groupby("Store")[TARGET].median()
    out["pred"] = out["pred"].fillna(valid["Store"].map(fallback).reset_index(drop=True))
    return out["pred"].to_numpy()


def add_store_level_features(train, valid):
    """Store sales levels computed from the TRAINING window only (no leakage)."""
    stats = train.groupby("Store")[TARGET].agg(StoreMeanSales="mean", StoreMedianSales="median")
    promo = train.groupby(["Store", "Promo"])[TARGET].mean().rename("StorePromoMean").reset_index()
    dow = train.groupby(["Store", "DayOfWeek"])[TARGET].mean().rename("StoreDowMean").reset_index()
    global_mean = train[TARGET].mean()      # fallback for stores unseen in training
    out = []
    for df in (train, valid):
        df = df.merge(stats, left_on="Store", right_index=True, how="left")
        df = df.merge(promo, on=["Store", "Promo"], how="left").merge(dow, on=["Store", "DayOfWeek"], how="left")
        df[["StoreMeanSales", "StoreMedianSales"]] = df[["StoreMeanSales", "StoreMedianSales"]].fillna(global_mean)
        for c in ["StorePromoMean", "StoreDowMean"]:
            df[c] = df[c].fillna(df["StoreMeanSales"])
        out.append(df)
    return out[0], out[1]


STORE_LEVEL = ["StoreMeanSales", "StoreMedianSales", "StorePromoMean", "StoreDowMean"]


def random_forest(train, valid, seed=42, sample=300_000):
    train, valid = add_store_level_features(train, valid)
    cols = FEATURES + STORE_LEVEL
    fit = train.sample(n=min(sample, len(train)), random_state=seed)
    model = RandomForestRegressor(n_estimators=60, max_depth=20, min_samples_leaf=3,
                                  n_jobs=-1, random_state=seed)
    model.fit(fit[cols], np.log1p(fit[TARGET]))
    pred = np.expm1(model.predict(valid[cols]))
    importance = sorted(zip(cols, model.feature_importances_), key=lambda x: -x[1])
    return pred, importance


NAIVE, RF = "Naive median", "Random forest"


def evaluate(train, valid, seed=42, sample=300_000):
    """Return overall RMSPE per model, feature importance, and validation rows with predictions."""
    out = valid.copy().reset_index(drop=True)
    out["pred_naive"] = naive_median(train, valid)
    out["pred_rf"], importance = random_forest(train, valid, seed=seed, sample=sample)
    results = {NAIVE: rmspe(out[TARGET], out["pred_naive"]), RF: rmspe(out[TARGET], out["pred_rf"])}
    return results, importance, out


MODEL_PRED_COLUMNS = {NAIVE: "pred_naive", RF: "pred_rf", "Gradient boosting (calibrated)": "pred_gbm"}


def rmspe_by_group(pred, group="StoreType"):
    rows = []
    for g, d in pred.groupby(group):
        for model, col in MODEL_PRED_COLUMNS.items():
            if col in d:
                rows.append({group: g, "model": model, "rmspe": rmspe(d[TARGET], d[col]), "rows": len(d)})
    return pd.DataFrame(rows)
