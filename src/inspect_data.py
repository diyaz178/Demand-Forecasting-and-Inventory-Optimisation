
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

train = pd.read_csv(
    DATA_DIR / "train.csv",
    dtype={"StateHoliday": "string"},
    low_memory=False
)
test = pd.read_csv(
    DATA_DIR / "test.csv",
    dtype={"StateHoliday": "string"},
    low_memory=False
)
store = pd.read_csv(DATA_DIR / "store.csv")
submission = pd.read_csv(DATA_DIR / "sample_submission.csv")

print("\n===== TRAIN DATA =====")
print(train.head())
print("Shape:", train.shape)

print("\n===== TEST DATA =====")
print(test.head())
print("Shape:", test.shape)

print("\n===== STORE DATA =====")
print(store.head())
print("Shape:", store.shape)

print("\n===== MISSING VALUES =====")
print(train.isnull().sum())

print("\n===== DATA TYPES =====")
print(train.dtypes)

print("\n===== SALES SUMMARY =====")
print(train["Sales"].describe())

