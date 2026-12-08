# Week 5 - UAT and refinement

## Change requests implemented
| CR | Change | Files |
|---|---|---|
| CR-01 | Six-week forward forecasts for every row of test.csv; stores with no test rows listed | `src/model.py`, `src/run_pipeline.py` (Stage 10) |
| CR-02 | One-store report for planners: `python -m src.store_report --store 262` | `src/store_report.py`, `src/visualise.py` |
| CR-03 | Plain-language errors with a "What to do" hint; traceback kept in the log only | `src/errors.py`, `src/run_pipeline.py` |
| CR-04 | Gradient boosting with recent-level features and a 3-fold correction factor (in progress) | `src/model.py` |
| CR-05 | Inventory guidance: safety stock and reorder point per store (sales value) | `src/inventory.py` |

## Run (Windows PowerShell, project root)
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -v                        # 39 tests
python -m src.run_pipeline                 # needs train.csv, test.csv, store.csv in data\raw\
python -m src.store_report --store 262     # report for one store
```

## Outputs (docs/week5)
`pipeline.log`, `model_results.csv`, `rmspe_by_store_type.csv`, `validation_predictions.csv`,
`forecast_next_6_weeks.csv`, `inventory_plan.csv`, `stores_without_forecast.csv`, charts `chart_*.png`,
`store_<n>_forecast.png`. Database tables: sales_clean, store_clean, test_clean, predictions,
forecasts, inventory_plan, model_results.

## UAT evidence
`uat/round1/` (Week 4 system) and `uat/round2/` (after changes): terminal output of each scenario.
These were produced on a public partial copy of the Rossmann data (Jan 2013 - Jul 2014, with the
next six weeks used as test.csv); re-run on the full data for final figures.
