"""Integration tests: run the real pipeline end to end on small generated CSV files.

These check that the components work together: loading -> cleaning -> SQLite
database -> features -> models -> outputs, plus data consistency across the
stages and transaction behaviour of the database layer.

Run: python -m pytest -v tests/test_integration.py
"""
import numpy as np
import pandas as pd
import pytest

from src import database as db
from src.data_loading import SchemaError
from src.run_pipeline import main

N_STORES, N_DAYS = 4, 168         # 24 weeks: 18 for training, 6 for validation


def make_raw_files(folder, drop_store_column=None):
    """Write train.csv, test.csv and store.csv that look like the Rossmann files,
    including the known problems: mixed StateHoliday types, closed days,
    an open day with zero sales and a duplicate row."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2015-01-05", periods=N_DAYS, freq="D")
    rows = []
    for s in range(1, N_STORES + 1):
        for d in dates:
            open_ = 0 if d.dayofweek == 6 else 1                       # closed on Sundays
            promo = int(d.dayofweek < 5 and (d.isocalendar().week % 2 == 0))
            sales = 0 if not open_ else int(4000 + 800 * s + 1500 * promo + rng.normal(0, 300))
            rows.append({"Store": s, "DayOfWeek": d.dayofweek + 1, "Date": d.strftime("%Y-%m-%d"),
                         "Sales": sales, "Customers": sales // 10, "Open": open_, "Promo": promo,
                         "StateHoliday": 0 if s % 2 else "0", "SchoolHoliday": 0})
    train = pd.DataFrame(rows)
    train.loc[5, "StateHoliday"] = "a"
    train.loc[10, ["Open", "Sales"]] = [1, 0]                              # open with zero sales
    train = pd.concat([train, train.iloc[[20]]], ignore_index=True)        # duplicate row
    train.to_csv(folder / "train.csv", index=False)

    store = pd.DataFrame({
        "Store": range(1, N_STORES + 1), "StoreType": ["a", "b", "c", "d"], "Assortment": ["a", "c", "a", "c"],
        "CompetitionDistance": [500.0, np.nan, 2000.0, 1200.0],
        "CompetitionOpenSinceMonth": [3.0, np.nan, 9.0, np.nan], "CompetitionOpenSinceYear": [2010.0, np.nan, 2014.0, np.nan],
        "Promo2": [0, 1, 0, 1], "Promo2SinceWeek": [np.nan, 10.0, np.nan, 40.0],
        "Promo2SinceYear": [np.nan, 2013.0, np.nan, 2014.0],
        "PromoInterval": [np.nan, "Jan,Apr,Jul,Oct", np.nan, "Feb,May,Aug,Nov"],
    })
    if drop_store_column:
        store = store.drop(columns=[drop_store_column])
    store.to_csv(folder / "store.csv", index=False)

    # six future weeks for stores 1-3 only (store 4 has no rows, like the 2014 gap stores)
    fut = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=42, freq="D")
    test = pd.DataFrame([{"Store": s, "DayOfWeek": d.dayofweek + 1, "Date": d.strftime("%Y-%m-%d"),
                          "Open": 0 if d.dayofweek == 6 else 1, "Promo": int(d.dayofweek < 5),
                          "StateHoliday": "0", "SchoolHoliday": 0} for s in (1, 2, 3) for d in fut])
    test.insert(0, "Id", range(1, len(test) + 1))
    test["Open"] = test["Open"].astype(float)
    test.loc[3, "Open"] = np.nan
    test.to_csv(folder / "test.csv", index=False)
    return train


def config_for(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    return {
        "raw_dir": str(raw), "processed_dir": str(tmp_path / "processed"),
        "reports_dir": str(tmp_path / "reports"), "database": str(tmp_path / "processed" / "test.db"),
        "files": {"train": "train.csv", "test": "test.csv", "store": "store.csv"},
        "validation_weeks": 6, "competition_distance_fill": "median", "random_seed": 42, "rf_sample_rows": 5000,
        "expected_stores": N_STORES,
    }


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipeline")
    cfg = config_for(tmp)
    raw = make_raw_files(tmp / "raw")
    out = main(cfg, make_charts=True)
    return {"cfg": cfg, "raw": raw, "out": out, "tmp": tmp}


# ---------- end-to-end flow ----------

def test_pipeline_runs_end_to_end(run):
    assert set(run["out"]["results"]) == {"Naive median", "Random forest", "Gradient boosting (calibrated)"}
    assert all(0 <= v < 1 for v in run["out"]["results"].values())


def test_all_validation_checks_pass(run):
    assert all(ok for _, ok, _ in run["out"]["checks"])


def test_expected_outputs_created(run):
    reports = run["tmp"] / "reports"
    for name in ["pipeline.log", "cleaning_log.csv", "validation_report.csv", "model_results.csv",
                 "rmspe_by_store_type.csv", "validation_predictions.csv",
                 "chart_weekly_sales.png", "chart_actual_vs_forecast.png",
                 "chart_rmspe_by_store_type.png", "chart_feature_importance.png",
                 "forecast_next_6_weeks.csv", "inventory_plan.csv", "stores_without_forecast.csv"]:
        assert (reports / name).exists(), name


def test_log_records_key_events(run):
    text = (run["tmp"] / "reports" / "pipeline.log").read_text(encoding="utf-8")
    for event in ["Stage 1", "schema check passed", "Stage 6", "committed to", "[PASS] database",
                  "RMSPE Naive median", "Stage 10", "Pipeline finished"]:
        assert event in text, event


# ---------- database layer and data consistency ----------

def test_database_tables_created(run):
    assert set(db.list_tables(run["out"]["db"])) == {"sales_clean", "store_clean", "test_clean", "predictions",
                                                      "forecasts", "inventory_plan", "model_results"}


def test_database_matches_memory(run):
    path, sales = run["out"]["db"], run["out"]["sales"]
    db_sales = db.read_table(path, "sales_clean")
    assert len(db_sales) == len(sales)
    assert db_sales["Sales"].sum() == pytest.approx(sales["Sales"].sum())
    assert db.row_count(path, "store_clean") == N_STORES


def test_row_counts_reconcile_with_cleaning_log(run):
    raw, sales = run["raw"], run["out"]["sales"]
    log = pd.read_csv(run["tmp"] / "reports" / "cleaning_log.csv").set_index("step")
    removed = log.loc[["drop_missing_critical", "drop_duplicate_store_days",
                       "remove_closed_days", "remove_open_zero_sales"], "rows_changed"].sum()
    assert len(raw) - removed == len(sales)
    assert log.loc["drop_duplicate_store_days", "rows_changed"] == 1
    assert log.loc["remove_open_zero_sales", "rows_changed"] == 1


def test_predictions_cover_validation_period(run):
    pred = db.read_table(run["out"]["db"], "predictions")
    sales = run["out"]["sales"]
    cutoff = sales["Date"].max() - pd.Timedelta(weeks=6)
    assert len(pred) == int((sales["Date"] > cutoff).sum())
    assert pred["Date"].min() > cutoff
    assert not pred[["pred_naive", "pred_rf", "pred_gbm"]].isna().any().any()
    assert (pred[["pred_naive", "pred_rf", "pred_gbm"]] > 0).all().all()


def test_test_file_cleaned_and_stored(run):
    t = db.read_table(run["out"]["db"], "test_clean")
    assert len(t) == 3 * 42 and not t["Open"].isna().any()


# ---------- transaction behaviour ----------

def test_failed_write_rolls_back(tmp_path):
    path = tmp_path / "tx.db"
    good = pd.DataFrame({"Store": [1, 2], "Sales": [100.0, 200.0]})
    db.save_tables(path, {"t1": good})
    with pytest.raises(Exception):
        db.save_tables(path, {"t1": pd.DataFrame({"Store": [9], "Sales": [9.0]}), "t2": "not a dataframe"})
    kept = db.read_table(path, "t1", ())
    assert kept["Store"].tolist() == [1, 2]            # first table NOT replaced: whole write rolled back
    assert "t2" not in db.list_tables(path)


def test_consistency_check_detects_orphan_store(tmp_path):
    path = tmp_path / "orphan.db"
    sales = pd.DataFrame({"Store": [1, 999], "Date": pd.to_datetime(["2015-01-05", "2015-01-05"]), "Sales": [10.0, 20.0]})
    store = pd.DataFrame({"Store": [1]})
    db.save_tables(path, {"sales_clean": sales, "store_clean": store})
    results = {name: ok for name, ok, _ in db.consistency_checks(path, sales, store)}
    assert results["db_no_orphan_stores"] is False


# ---------- failure scenarios ----------

def test_missing_column_stops_pipeline(tmp_path):
    cfg = config_for(tmp_path)
    make_raw_files(tmp_path / "raw", drop_store_column="StoreType")
    with pytest.raises(SchemaError, match="StoreType"):
        main(cfg, make_charts=False)
    assert "Pipeline stopped: SchemaError" in (tmp_path / "reports" / "pipeline.log").read_text(encoding="utf-8")


def test_missing_file_gives_clear_error(tmp_path):
    cfg = config_for(tmp_path)                     # raw folder is empty
    with pytest.raises(FileNotFoundError, match="data/raw"):
        main(cfg, make_charts=False)


# ---------- Week 5 change requests ----------

def test_cr01_forward_forecasts_cover_every_test_row(run):
    fc = db.read_table(run["out"]["db"], "forecasts")
    test = pd.read_csv(run["tmp"] / "raw" / "test.csv")
    assert len(fc) == len(test) and set(fc["Id"]) == set(test["Id"])
    assert fc["Date"].min() > run["out"]["sales"]["Date"].max()          # truly future dates
    assert (fc.loc[fc["Open"] == 0, "Forecast"] == 0).all()               # closed days forecast as 0
    assert (fc.loc[fc["Open"] == 1, "Forecast"] > 0).all()


def test_cr01_stores_without_forecast_listed(run):
    missing = pd.read_csv(run["tmp"] / "reports" / "stores_without_forecast.csv")
    assert missing["Store"].tolist() == [4]
    assert "1 stores have no rows in test.csv" in (run["tmp"] / "reports" / "pipeline.log").read_text(encoding="utf-8")


def test_cr05_inventory_plan_one_row_per_forecast_store(run):
    plan = db.read_table(run["out"]["db"], "inventory_plan", ())
    assert sorted(plan["Store"]) == [1, 2, 3]
    assert (plan["ReorderPoint"] > plan["SafetyStock"]).all() and (plan["SafetyStock"] >= 0).all()


def test_cr02_store_report_for_valid_store(run):
    from src.store_report import build_report
    r = build_report(2, run["cfg"])
    assert len(r["weekly"]) == 6 and r["total"] > 0 and r["chart"].exists()
    assert r["accuracy"] is not None and len(r["plan"]) == 1


@pytest.mark.parametrize("store, message", [(999, "does not exist"), (4, "has no rows in test.csv")])
def test_cr02_store_report_rejects_bad_store(run, store, message):
    from src.errors import UserError
    from src.store_report import build_report
    with pytest.raises(UserError, match=message):
        build_report(store, run["cfg"], make_chart=False)


def test_cr03_cli_shows_plain_error_without_traceback(tmp_path, capsys, monkeypatch):
    from src import run_pipeline
    cfg = config_for(tmp_path)
    make_raw_files(tmp_path / "raw", drop_store_column="StoreType")
    monkeypatch.setattr(run_pipeline, "load_config", lambda: cfg)
    assert run_pipeline.cli() == 1
    err = capsys.readouterr().err
    assert "\nERROR: store.csv is missing required column(s): ['StoreType']\n" in err
    assert "What to do:" in err and "Traceback" not in err
    assert "Traceback" in (tmp_path / "reports" / "pipeline.log").read_text(encoding="utf-8")   # details kept in log
