"""SQLite data layer for cleaned data, features and model outputs.

All writes for one pipeline run happen inside a single transaction: either
every table is written, or (on any error) none are and the previous contents
stay in place. This keeps the database consistent if a run fails half-way.
"""
import sqlite3
from contextlib import closing

import pandas as pd


def connect(path):
    # isolation_level=None: we issue BEGIN/COMMIT/ROLLBACK ourselves, so one
    # transaction covers every table in a run. (pandas.to_sql commits on its
    # own, which would break this, so rows are inserted with plain SQL.)
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def df_types(df):
    """Frame with SQL-friendly dtypes, used only to build the CREATE TABLE statement."""
    t = df.head(0).copy()
    for col in t.columns:
        if pd.api.types.is_datetime64_any_dtype(t[col]) or pd.api.types.is_string_dtype(t[col]):
            t[col] = t[col].astype(object)
    return t


def save_tables(db_path, tables):
    """Write {table_name: DataFrame} atomically. Returns {table_name: rows written}."""
    written = {}
    with closing(connect(db_path)) as conn:
        try:
            conn.execute("BEGIN")
            for name, df in tables.items():
                out = df.copy()
                for col in out.columns:
                    if pd.api.types.is_datetime64_any_dtype(out[col]):
                        out[col] = out[col].dt.strftime("%Y-%m-%d")
                    elif pd.api.types.is_string_dtype(out[col]):
                        out[col] = out[col].astype(object)
                out = out.astype(object).where(out.notna(), None)
                conn.execute(f'DROP TABLE IF EXISTS "{name}"')
                conn.execute(pd.io.sql.get_schema(df_types(df), name))
                cols = ", ".join(f'"{c}"' for c in out.columns)
                marks = ", ".join("?" * len(out.columns))
                conn.executemany(f'INSERT INTO "{name}" ({cols}) VALUES ({marks})',
                                 out.itertuples(index=False, name=None))
                written[name] = len(out)
            if "sales_clean" in tables:
                conn.execute("CREATE INDEX idx_sales_store_date ON sales_clean (Store, Date)")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return written


def read_table(db_path, name, parse_dates=("Date",)):
    with closing(connect(db_path)) as conn:
        df = pd.read_sql(f'SELECT * FROM "{name}"', conn)
    for col in parse_dates:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def row_count(db_path, name):
    with closing(connect(db_path)) as conn:
        return conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]


def list_tables(db_path):
    with closing(connect(db_path)) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    return [r[0] for r in rows]


def consistency_checks(db_path, sales, store):
    """Compare what is in the database with the in-memory DataFrames."""
    db_sales = read_table(db_path, "sales_clean")
    with closing(connect(db_path)) as conn:
        orphans = conn.execute(
            "SELECT COUNT(*) FROM sales_clean s LEFT JOIN store_clean t ON s.Store = t.Store WHERE t.Store IS NULL"
        ).fetchone()[0]
        dup = conn.execute(
            "SELECT COUNT(*) FROM (SELECT Store, Date FROM sales_clean GROUP BY Store, Date HAVING COUNT(*) > 1)"
        ).fetchone()[0]
    return [
        ("db_sales_row_count", len(db_sales) == len(sales), f"{len(db_sales):,} in DB vs {len(sales):,} in memory"),
        ("db_store_row_count", row_count(db_path, "store_clean") == len(store), f"{len(store):,} stores"),
        ("db_sales_total_matches", abs(db_sales["Sales"].sum() - sales["Sales"].sum()) < 1e-6,
         f"total sales {db_sales['Sales'].sum():,.0f}"),
        ("db_no_orphan_stores", orphans == 0, f"{orphans} sales rows without a store"),
        ("db_unique_store_date", dup == 0, f"{dup} duplicated Store+Date keys"),
    ]
