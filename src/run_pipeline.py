"""End-to-end MVP pipeline (Week 5: refined after UAT).

Run from the project root:
    python -m src.run_pipeline

Stages: load + schema check -> profile -> clean -> validate -> save to SQLite
(one transaction) -> DB consistency checks -> features -> validate -> time
split -> three models compared -> outputs and charts -> six-week forward
forecasts and inventory plan (CR-01, CR-04, CR-05).

Key events are written to <reports_dir>/pipeline.log as well as the screen.
Known errors are shown as a plain message without a traceback (CR-03).
"""
import logging
import sys
import time

import pandas as pd

from . import data_cleaning as dc
from . import database as db
from . import visualise as viz
from .baseline_model import evaluate, rmspe_by_group
from .errors import friendly_exit
from .inventory import inventory_plan, stores_without_forecast
from .model import GBM, evaluate_gbm, forecast_future
from .data_loading import load_config, load_raw, resolve
from .feature_engineering import FEATURES, build_features, time_split
from .validation import rmspe, check_clean_sales, check_clean_store, check_features

log = logging.getLogger("pipeline")
details = logging.getLogger("pipeline_details")   # writes tracebacks to the log file only


def setup_logging(log_path):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    for h in (logging.StreamHandler(), file_handler):
        h.setFormatter(fmt)
        log.addHandler(h)
    details.handlers.clear()
    details.propagate = False
    details.addHandler(file_handler)


def profile(name, df):
    log.info(f"{name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    missing = df.isna().sum()
    missing = {k: int(v) for k, v in missing[missing > 0].items()}
    log.info(f"  missing values: {missing if missing else 'none'}")
    if "StateHoliday" in df.columns:
        counts = df["StateHoliday"].astype(object).fillna("<missing>").value_counts()
        log.info(f"  StateHoliday values: { {k: int(v) for k, v in counts.items()} }")
    if "Open" in df.columns and "Sales" in df.columns:
        log.info(f"  closed days (Open=0): {int((df['Open'] == 0).sum()):,}")
        log.info(f"  open with zero sales: {int(((df['Open'] == 1) & (df['Sales'] == 0)).sum()):,}")
    if "Date" in df.columns:
        log.info(f"  date range: {df['Date'].min().date()} to {df['Date'].max().date()}")


def run_checks(checks, stage):
    for name, ok, detail in checks:
        (log.info if ok else log.error)(f"  [{'PASS' if ok else 'FAIL'}] {stage}: {name} - {detail}")
    failed = [c for c in checks if not c[1]]
    if failed:
        raise AssertionError(f"{len(failed)} validation check(s) failed at stage '{stage}'")
    return list(checks)


def main(config=None, make_charts=True):
    t0 = time.time()
    cfg = config or load_config()
    out_dir, rep_dir = resolve(cfg["processed_dir"]), resolve(cfg["reports_dir"])
    db_path = resolve(cfg["database"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(rep_dir / "pipeline.log")
    cleaning_log, checks = [], []

    try:
        log.info("=== Stage 1: load raw data and check schema ===")
        train, test, store = load_raw(cfg)
        log.info("  schema check passed for train.csv, store.csv" + (", test.csv" if test is not None else ""))

        log.info("=== Stage 2: profile BEFORE cleaning ===")
        profile("train.csv (raw)", train)
        profile("store.csv (raw)", store)

        log.info("=== Stage 3: clean ===")
        sales = dc.clean_sales(train, cleaning_log)
        store_c = dc.clean_store(store, cleaning_log, cfg["competition_distance_fill"])
        test_c = dc.clean_test(test, cleaning_log) if test is not None else None
        for row in cleaning_log:
            log.info(f"  {row['step']}: {row['rows_before']:,} -> {row['rows_after']:,} | {row['note']}")
        pd.DataFrame(cleaning_log).to_csv(rep_dir / "cleaning_log.csv", index=False)

        log.info("=== Stage 4: profile AFTER cleaning ===")
        profile("sales (clean)", sales)
        profile("store (clean)", store_c)

        log.info("=== Stage 5: validation checks (clean data) ===")
        checks += run_checks(check_clean_sales(sales), "clean_sales")
        checks += run_checks(check_clean_store(store_c, cfg.get("expected_stores", 1115)), "clean_store")

        log.info("=== Stage 6: save to SQLite database (single transaction) ===")
        tables = {"sales_clean": sales, "store_clean": store_c}
        if test_c is not None:
            tables["test_clean"] = test_c
        written = db.save_tables(db_path, tables)
        log.info(f"  committed to {db_path.name}: {written}")
        checks += run_checks(db.consistency_checks(db_path, sales, store_c), "database")

        log.info("=== Stage 7: feature engineering (from database) ===")
        feats = build_features(db.read_table(db_path, "sales_clean"), db.read_table(db_path, "store_clean", ()))
        checks += run_checks(check_features(feats, FEATURES, expected_rows=len(sales)), "features")
        log.info(f"  {len(FEATURES)} model features: {', '.join(FEATURES)}")
        feats.to_csv(out_dir / "train_features.csv", index=False)

        log.info("=== Stage 8: time-based split and model comparison ===")
        tr, va, cutoff = time_split(feats, cfg["validation_weeks"])
        log.info(f"  training rows: {len(tr):,} (to {cutoff.date()}) | validation rows: {len(va):,} "
                 f"({va['Date'].min().date()} to {va['Date'].max().date()})")
        results, importance, pred = evaluate(tr, va, seed=cfg["random_seed"], sample=cfg.get("rf_sample_rows", 300_000))
        gbm_pred, factor = evaluate_gbm(tr, va, cutoff, cfg["validation_weeks"], cfg["random_seed"])
        pred["pred_gbm"] = gbm_pred
        results[GBM] = rmspe(pred["Sales"], pred["pred_gbm"])
        log.info(f"  calibration factor learned on inner hold-out: {factor:.3f}")
        for k, v in results.items():
            log.info(f"  RMSPE {k}: {v:.4f}")
        best = min(results, key=results.get)
        gain = 1 - results[best] / results["Naive median"]
        log.info(f"  best model: {best} ({gain:.1%} lower RMSPE than the naive benchmark)")
        by_type = rmspe_by_group(pred, "StoreType")
        for _, r in by_type.iterrows():
            log.info(f"  RMSPE store type {r['StoreType']} | {r['model']}: {r['rmspe']:.4f} ({r['rows']:,} rows)")
        log.info("  top 5 features: " + ", ".join(f"{n} ({w:.3f})" for n, w in importance[:5]))

        log.info("=== Stage 9: save outputs and charts ===")
        pcols = ["Store", "Date", "StoreType", "Sales", "pred_naive", "pred_rf", "pred_gbm"]
        db.save_tables(db_path, {"predictions": pred[pcols]})
        pred[pcols].to_csv(rep_dir / "validation_predictions.csv", index=False)
        pd.DataFrame(checks, columns=["check", "passed", "detail"]).to_csv(rep_dir / "validation_report.csv", index=False)
        pd.DataFrame(results.items(), columns=["model", "rmspe"]).to_csv(rep_dir / "model_results.csv", index=False)
        by_type.to_csv(rep_dir / "rmspe_by_store_type.csv", index=False)
        pd.DataFrame(importance, columns=["feature", "importance"]).to_csv(rep_dir / "feature_importance.csv", index=False)
        if make_charts:
            viz.weekly_sales_trend(sales, rep_dir / "chart_weekly_sales.png")
            viz.actual_vs_predicted(pred, "pred_gbm", rep_dir / "chart_actual_vs_forecast.png")
            viz.error_by_store_type(by_type, rep_dir / "chart_rmspe_by_store_type.png")
            viz.feature_importance(importance, rep_dir / "chart_feature_importance.png")
            log.info("  4 charts saved (chart_*.png)")
        log.info("=== Stage 10: six-week forward forecasts and inventory plan ===")
        forecasts = plan = None
        if test_c is not None:
            future = build_features(test_c.assign(Sales=0.0), store_c).drop(columns=["Sales"])
            forecasts = forecast_future(feats, future, factor, cfg["validation_weeks"], cfg["random_seed"])
            fcols = ["Id", "Store", "Date", "DayOfWeek", "Open", "Promo", "StateHoliday", "Forecast"]
            forecasts = forecasts[fcols]
            log.info(f"  {len(forecasts):,} forecasts for {forecasts['Store'].nunique():,} stores, "
                     f"{forecasts['Date'].min().date()} to {forecasts['Date'].max().date()}")
            missing = stores_without_forecast(store_c, forecasts)
            if len(missing):
                log.warning(f"  {len(missing)} stores have no rows in test.csv, so no forecast (listed in stores_without_forecast.csv)")
            missing.to_csv(rep_dir / "stores_without_forecast.csv", index=False)
            inv = cfg.get("inventory", {})
            plan = inventory_plan(forecasts, pred.rename(columns={"pred_gbm": "pred"})[["Store", "Sales", "pred"]],
                                  inv.get("lead_time_days", 7), inv.get("service_level", 0.95))
            log.info(f"  inventory plan for {len(plan):,} stores (lead time {inv.get('lead_time_days', 7)} days, "
                     f"service level {inv.get('service_level', 0.95):.0%}; values in sales value, not units)")
            db.save_tables(db_path, {"forecasts": forecasts, "inventory_plan": plan,
                                     "model_results": pd.DataFrame(results.items(), columns=["model", "rmspe"])})
            forecasts.to_csv(rep_dir / "forecast_next_6_weeks.csv", index=False)
            plan.to_csv(rep_dir / "inventory_plan.csv", index=False)
        else:
            log.warning("  test.csv not found: forward forecasts skipped")

        log.info(f"  {sum(c[1] for c in checks)}/{len(checks)} validation checks passed")
        log.info(f"Pipeline finished in {time.time() - t0:.1f} s. Outputs in {cfg['reports_dir']} and {cfg['processed_dir']}.")
        return {"results": results, "checks": checks, "predictions": pred, "sales": sales, "store": store_c,
                "db": db_path, "forecasts": forecasts, "plan": plan, "factor": factor}
    except Exception as exc:
        log.error(f"Pipeline stopped: {type(exc).__name__}: {exc}")
        details.error("Technical details for the error above", exc_info=True)   # file only
        raise


def cli():
    """Command-line entry point: plain-language errors instead of tracebacks (CR-03)."""
    cfg = load_config()
    try:
        main(cfg)
        return 0
    except Exception as exc:  # noqa: BLE001 - shown to the user in plain words
        return friendly_exit(exc, resolve(cfg["reports_dir"]) / "pipeline.log")


if __name__ == "__main__":
    sys.exit(cli())
