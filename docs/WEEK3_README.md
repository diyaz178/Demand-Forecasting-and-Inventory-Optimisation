# Week 3 - Data cleaning, feature pipeline and baseline

## How to run (Windows PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# place train.csv, test.csv and store.csv in data\raw\
python -m pytest -v
python -m src.run_pipeline
```

## Modules
| File | Purpose |
|---|---|
| `src/data_loading.py` | Reads the CSVs with a fixed dtype map (fixes the StateHoliday mixed type, parses Date) |
| `src/data_cleaning.py` | Cleaning rules, each logged to `docs/week3/cleaning_log.csv` |
| `src/feature_engineering.py` | Store merge, calendar, competition and Promo2 features; time-based split |
| `src/validation.py` | PASS/FAIL data checks after every stage; RMSPE metric |
| `src/baseline_model.py` | Naive median benchmark and random forest baseline |
| `src/run_pipeline.py` | Runs every stage in order and writes the evidence files |
| `tests/test_pipeline.py` | 13 unit tests covering success and failure scenarios |

## Outputs
- `data/processed/train_features.csv`, `data/processed/test_clean.csv` (git-ignored)
- `docs/week3/cleaning_log.csv`, `validation_report.csv`, `baseline_results.csv`, `feature_importance.csv`
