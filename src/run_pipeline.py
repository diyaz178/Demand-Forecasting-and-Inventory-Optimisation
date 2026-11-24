"""End-to-end Week 3 pipeline.

Run from the project root:
    python -m src.run_pipeline

Stages: load -> profile (before) -> clean -> validate -> features -> validate
-> time split -> baseline evaluation -> save outputs and evidence files.
"""
import time
from pathlib import Path

import pandas as pd

from . import data_cleaning as dc
from .baseline_model import evaluate
from .data_loading import PROJECT_ROOT, load_config, load_raw
from .feature_engineering import FEATURES, build_features, time_split
from .validation import assert_all, check_clean_sales, check_clean_store, check_features


def profile(name, df):
    print(f"\n{name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    print("  missing values:", {k: int(v) for k, v in missing.items()} if len(missing) else "none")
    if "StateHoliday" in df.columns:
        counts = df["StateHoliday"].astype(object).fillna("<missing>").value_counts()
        print("  StateHoliday values:", {k: int(v) for k, v in counts.items()})
    if "Open" in df.columns and "Sales" in df.columns:
        print(f"  closed days (Open=0): {int((df['Open'] == 0).sum()):,}")
        print(f"  open with zero sales: {int(((df['Open'] == 1) & (df['Sales'] == 0)).sum()):,}")
    if "Date" in df.columns:
        print(f"  date range: {df['Date'].min().date()} to {df['Date'].max().date()}")


def main():
    t0 = time.time()
    cfg = load_config()
    out_dir = PROJECT_ROOT / cfg["processed_dir"]
    rep_dir = PROJECT_ROOT / cfg["reports_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    log = []

    print("=== Stage 1: load raw data ===")
    train, test, store = load_raw(cfg)
    print("=== Stage 2: profile BEFORE cleaning ===")
    profile("train.csv (raw)", train)
    profile("store.csv (raw)", store)

    print("\n=== Stage 3: clean ===")
    sales = dc.clean_sales(train, log)
    store_c = dc.clean_store(store, log, cfg["competition_distance_fill"])
    if test is not None:
        test_c = dc.clean_test(test, log)
        test_c.to_csv(out_dir / "test_clean.csv", index=False)
    pd.DataFrame(log).to_csv(rep_dir / "cleaning_log.csv", index=False)
    for row in log:
        print(f"  {row['step']}: {row['rows_before']:,} -> {row['rows_after']:,} | {row['note']}")

    print("\n=== Stage 4: profile AFTER cleaning ===")
    profile("sales (clean)", sales)
    profile("store (clean)", store_c)

    print("\n=== Stage 5: validation checks (clean data) ===")
    checks = assert_all(check_clean_sales(sales), "clean_sales")
    checks += assert_all(check_clean_store(store_c), "clean_store")

    print("\n=== Stage 6: feature engineering ===")
    feats = build_features(sales, store_c)
    checks += assert_all(check_features(feats, FEATURES, expected_rows=len(sales)), "features")
    print(f"  {len(FEATURES)} model features: {', '.join(FEATURES)}")
    feats.to_csv(out_dir / "train_features.csv", index=False)

    print("\n=== Stage 7: time-based split and baseline evaluation ===")
    tr, va, cutoff = time_split(feats, cfg["validation_weeks"])
    print(f"  training rows: {len(tr):,} (to {cutoff.date()}) | validation rows: {len(va):,}")
    results, importance = evaluate(tr, va, seed=cfg["random_seed"])
    for k, v in results.items():
        print(f"  RMSPE {k}: {v:.4f}")
    print("  top 5 features:", ", ".join(f"{n} ({w:.3f})" for n, w in importance[:5]))

    pd.DataFrame(checks, columns=["check", "passed", "detail"]).to_csv(rep_dir / "validation_report.csv", index=False)
    pd.DataFrame(results.items(), columns=["model", "rmspe"]).to_csv(rep_dir / "baseline_results.csv", index=False)
    pd.DataFrame(importance, columns=["feature", "importance"]).to_csv(rep_dir / "feature_importance.csv", index=False)
    print(f"\nPipeline finished in {time.time() - t0:.1f} s. Outputs in {cfg['processed_dir']} and {cfg['reports_dir']}.")


if __name__ == "__main__":
    main()
