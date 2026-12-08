"""Week 5 forecasting model (CR-04) and forward forecasts (CR-01).

Gradient boosting (scikit-learn HistGradientBoostingRegressor) on the
engineered features plus "recent level" features. Recent features are always
computed from sales BEFORE a forecast origin, exactly as they would be when a
real six-week forecast is made, so no future sales leak into the inputs.

Training examples are built from several past six-week blocks, each with its
own origin. A small correction factor is learned on an inner hold-out (the
last six weeks of the training data) because the log-scale model tends to
over-forecast slightly; the factor (mean of three inner folds) is then
applied to all forecasts.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .baseline_model import STORE_LEVEL, add_store_level_features
from .feature_engineering import FEATURES, TARGET
from .validation import rmspe

RECENT = ["Recent4w", "Recent8w", "Recent13w", "RecentDowPromo", "StoreMonthIndex"]
MODEL_COLUMNS = FEATURES + STORE_LEVEL + RECENT
GBM = "Gradient boosting (calibrated)"


def recent_features(history, rows, origin):
    """Add recent-level features to `rows` using only `history` up to `origin`."""
    h = history[history["Date"] <= origin]
    out = rows.copy()
    for w in (4, 8, 13):
        m = h[h["Date"] > origin - pd.Timedelta(weeks=w)].groupby("Store")[TARGET].mean().rename(f"Recent{w}w")
        out = out.merge(m, left_on="Store", right_index=True, how="left")
    last13 = h[h["Date"] > origin - pd.Timedelta(weeks=13)]
    dow = last13.groupby(["Store", "DayOfWeek", "Promo"])[TARGET].mean().rename("RecentDowPromo").reset_index()
    out = out.merge(dow, on=["Store", "DayOfWeek", "Promo"], how="left")
    if len(h):
        idx = (h.groupby(["Store", "Month"])[TARGET].mean() / h.groupby("Store")[TARGET].mean()).rename("StoreMonthIndex")
        out = out.merge(idx.reset_index(), on=["Store", "Month"], how="left")
    else:
        out["StoreMonthIndex"] = np.nan
    fallback = out["StoreMeanSales"] if "StoreMeanSales" in out else history[TARGET].mean()
    for c in ["Recent4w", "Recent8w", "Recent13w", "RecentDowPromo"]:
        out[c] = out[c].fillna(out["Recent13w"]).fillna(fallback)
    out["StoreMonthIndex"] = out["StoreMonthIndex"].fillna(1.0)
    return out


def training_set(train, origin, horizon_weeks=6, n_blocks=8):
    """Stack past six-week blocks, each with features from its own origin."""
    blocks = []
    for k in range(1, n_blocks + 1):
        o = origin - pd.Timedelta(weeks=horizon_weeks * k)
        blk = train[(train["Date"] > o) & (train["Date"] <= o + pd.Timedelta(weeks=horizon_weeks))]
        if len(blk) and (train["Date"] <= o).any():
            blocks.append(recent_features(train, blk, o))
    if not blocks:
        raise ValueError("Not enough history to build training blocks for the forecasting model")
    return pd.concat(blocks, ignore_index=True)


def _fit(T, seed):
    m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.08, max_leaf_nodes=63,
                                      min_samples_leaf=40, random_state=seed)
    m.fit(T[MODEL_COLUMNS], np.log1p(T[TARGET]))
    return m


def calibration_factor(T, horizon_weeks=6, seed=42, folds=3, grid=np.arange(0.95, 1.0301, 0.005)):
    """Learn the correction factor on the last `folds` six-week blocks of the
    training examples and return the MEAN of the per-fold best factors.

    UAT round 2 showed that a factor from one fold is unstable (0.95 to 1.03
    depending on the period), so the average of three folds is used.
    """
    best = []
    for k in range(1, folds + 1):
        cut = T["Date"].max() - pd.Timedelta(weeks=horizon_weeks * k)
        t_in = T[T["Date"] <= cut]
        v_in = T[(T["Date"] > cut) & (T["Date"] <= cut + pd.Timedelta(weeks=horizon_weeks))]
        if len(t_in) < 100 or len(v_in) < 20:
            continue
        p = np.expm1(_fit(t_in, seed).predict(v_in[MODEL_COLUMNS]))
        best.append(float(min(grid, key=lambda f: rmspe(v_in[TARGET], p * f))))
    return round(float(np.mean(best)), 4) if best else 1.0


def evaluate_gbm(train, valid, cutoff, horizon_weeks=6, seed=42):
    """Fit on training blocks, forecast the validation period from the cutoff."""
    train_s, valid_s = add_store_level_features(train, valid)
    T = training_set(train_s, cutoff, horizon_weeks)
    factor = calibration_factor(T, horizon_weeks, seed)
    model = _fit(T, seed)
    V = recent_features(train_s, valid_s, cutoff)
    pred = np.expm1(model.predict(V[MODEL_COLUMNS])) * factor
    return pred, factor


def forecast_future(history, future, factor, horizon_weeks=6, seed=42):
    """Retrain on ALL history and forecast the future rows (test.csv period).

    Closed days are forecast as 0 sales. Returns `future` with a Forecast column.
    """
    origin = history["Date"].max()
    hist_s, fut_s = add_store_level_features(history, future)
    T = training_set(hist_s, origin + pd.Timedelta(weeks=horizon_weeks), horizon_weeks)
    model = _fit(T, seed)
    F = recent_features(hist_s, fut_s, origin)
    out = future.copy().reset_index(drop=True)
    out["Forecast"] = np.expm1(model.predict(F[MODEL_COLUMNS])) * factor
    out.loc[out["Open"] == 0, "Forecast"] = 0.0
    return out
