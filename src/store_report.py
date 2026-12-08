"""One-store forecast report for planners (CR-02).

Run from the project root after the pipeline:
    python -m src.store_report --store 262

Prints the store's six-week forecast by week, its validation accuracy and its
inventory guidance, and saves a chart to <reports_dir>/store_<n>_forecast.png.
"""
import argparse
import sys

import pandas as pd

from . import database as db
from . import visualise as viz
from .errors import UserError, friendly_exit
from .data_loading import load_config, resolve
from .validation import rmspe


def build_report(store, cfg=None, make_chart=True):
    cfg = cfg or load_config()
    path = resolve(cfg["database"])
    if not path.exists():
        raise FileNotFoundError(f"Database not found: {path}. Run python -m src.run_pipeline first.")
    tables = db.list_tables(path)
    if "forecasts" not in tables:
        raise UserError("No forecasts in the database yet. Run python -m src.run_pipeline with test.csv in data\\raw.")
    stores = db.read_table(path, "store_clean", ())
    if store not in set(stores["Store"]):
        raise UserError(f"Store {store} does not exist. Store numbers run from {stores['Store'].min()} to {stores['Store'].max()}.")
    fc = db.read_table(path, "forecasts")
    f = fc[fc["Store"] == store].sort_values("Date")
    if f.empty:
        raise UserError(f"Store {store} has no rows in test.csv, so it has no forecast "
                        f"(see stores_without_forecast.csv).")
    info = stores[stores["Store"] == store].iloc[0]
    f = f.assign(Week=((f["Date"] - f["Date"].min()).dt.days // 7) + 1)
    weekly = f.groupby("Week").agg(From=("Date", "min"), To=("Date", "max"), OpenDays=("Open", "sum"),
                                   Forecast=("Forecast", "sum")).reset_index()
    pred = db.read_table(path, "predictions")
    p = pred[pred["Store"] == store]
    acc = rmspe(p["Sales"], p["pred_gbm"]) if len(p) else None
    plan = db.read_table(path, "inventory_plan", ())
    plan = plan[plan["Store"] == store]
    chart = None
    if make_chart:
        chart = resolve(cfg["reports_dir"]) / f"store_{store}_forecast.png"
        chart.parent.mkdir(parents=True, exist_ok=True)
        viz.store_forecast_chart(db.read_table(path, "sales_clean"), f, store, chart)
    return {"store": store, "type": info["StoreType"], "assortment": info["Assortment"], "weekly": weekly,
            "total": float(f["Forecast"].sum()), "accuracy": acc, "plan": plan, "chart": chart}


def print_report(r):
    print(f"\nSTORE {r['store']}  (type {r['type']}, assortment {r['assortment']})")
    print("Six-week sales forecast")
    for _, w in r["weekly"].iterrows():
        print(f"  Week {int(w['Week'])}  {w['From']:%d %b} - {w['To']:%d %b}  "
              f"open {int(w['OpenDays'])} days   {w['Forecast']:>10,.0f}")
    print(f"  Total{'':29}{r['total']:>10,.0f}")
    if r["accuracy"] is not None:
        print(f"Accuracy on the last six known weeks: RMSPE {r['accuracy']:.3f} "
              f"(forecasts were on average about {r['accuracy']:.0%} away from actual sales)")
    if len(r["plan"]):
        pl = r["plan"].iloc[0]
        print(f"Inventory guidance (sales value, lead time {int(pl['LeadTimeDays'])} days, "
              f"service level {pl['ServiceLevel']:.0%}):")
        print(f"  safety stock {pl['SafetyStock']:,.0f}   reorder point {pl['ReorderPoint']:,.0f}")
    if r["chart"]:
        print(f"Chart saved: {r['chart']}")


def cli(argv=None):
    parser = argparse.ArgumentParser(description="Six-week forecast report for one store")
    parser.add_argument("--store", type=int, required=True, help="store number, e.g. 262")
    args = parser.parse_args(argv)
    try:
        print_report(build_report(args.store))
        return 0
    except Exception as exc:  # noqa: BLE001 - shown to the user in plain words
        return friendly_exit(exc)


if __name__ == "__main__":
    sys.exit(cli())
