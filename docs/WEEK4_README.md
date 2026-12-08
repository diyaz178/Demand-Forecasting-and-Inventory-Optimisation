# Week 4 - MVP Phase 2: database layer, integration testing, logging and charts

## What changed since Week 3
| File | Change |
|---|---|
| `src/database.py` | NEW. SQLite data layer. All tables for a run are written in ONE transaction (all or nothing), plus DB consistency checks. |
| `src/visualise.py` | NEW. Four charts saved to `docs/week4/`. |
| `src/run_pipeline.py` | Now 9 stages, writes key events to `docs/week4/pipeline.log`, saves cleaned data to SQLite and builds features FROM the database. |
| `src/data_loading.py` | Schema check (required columns) and clear error if a file is missing. |
| `src/baseline_model.py` | Returns predictions and RMSPE by store type. |
| `src/validation.py` | Expected store count comes from config. |
| `tests/test_integration.py` | NEW. 13 integration tests: end-to-end run, DB consistency, transaction rollback, failure scenarios. |
| `config/pipeline_config.json` | Database path, reports folder `docs/week4`, expected store count. |

## How to run (Windows PowerShell, from the project root)
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -v                     # 26 tests: 13 unit + 13 integration
python -m src.run_pipeline              # needs train.csv, test.csv, store.csv in data\raw\
```

## Outputs (docs/week4)
`pipeline.log`, `cleaning_log.csv`, `validation_report.csv`, `model_results.csv`,
`rmspe_by_store_type.csv`, `feature_importance.csv`, `validation_predictions.csv`,
`chart_weekly_sales.png`, `chart_actual_vs_forecast.png`, `chart_rmspe_by_store_type.png`,
`chart_feature_importance.png`. The database `data/processed/rossmann.db` is git-ignored.
