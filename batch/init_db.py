"""Initialize SQLite database with input_data and predictions tables for batch inference."""

import argparse
import sqlite3
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "ufc_predictions.db"
TEST_DATA_PATH = BASE_DIR / "data" / "test_data.joblib"


def create_tables(conn: sqlite3.Connection, feature_columns: list[str], sample_df: pd.DataFrame) -> None:
    """Create input_data and predictions tables if they do not exist."""
    # Map pandas dtypes to SQLite column types
    col_defs = ["id INTEGER PRIMARY KEY AUTOINCREMENT"]
    for col in feature_columns:
        dtype = sample_df[col].dtype
        if pd.api.types.is_integer_dtype(dtype):
            sql_type = "INTEGER"
        elif pd.api.types.is_float_dtype(dtype):
            sql_type = "REAL"
        else:
            sql_type = "TEXT"
        # Quote column names because some contain '/' (e.g. R_win_by_KO/TKO)
        col_defs.append(f'"{col}" {sql_type}')

    create_input_sql = f"""
    CREATE TABLE IF NOT EXISTS input_data (
        {", ".join(col_defs)}
    );
    """

    create_predictions_sql = """
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY,
        prediction TEXT NOT NULL,
        prediction_timestamp TEXT NOT NULL,
        FOREIGN KEY (id) REFERENCES input_data(id)
    );
    """

    conn.execute(create_input_sql)
    conn.execute(create_predictions_sql)
    conn.commit()


def seed_input_data(conn: sqlite3.Connection, X_test: pd.DataFrame, n_rows: int, offset: int = 0) -> int:
    """Insert n_rows from X_test into input_data starting at offset."""
    batch_df = X_test.iloc[offset : offset + n_rows].copy()
    if batch_df.empty:
        return 0

    batch_df.to_sql("input_data", conn, if_exists="append", index=False)
    return len(batch_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize UFC batch prediction database.")
    parser.add_argument("--rows", type=int, default=20, help="Number of fights to insert into input_data.")
    parser.add_argument("--offset", type=int, default=0, help="Row offset in X_test.")
    parser.add_argument("--reset", action="store_true", help="Drop existing tables before creating.")
    args = parser.parse_args()

    X_test, _ = joblib.load(TEST_DATA_PATH)
    feature_columns = list(X_test.columns)

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        if args.reset:
            conn.execute("DROP TABLE IF EXISTS predictions;")
            conn.execute("DROP TABLE IF EXISTS input_data;")
            conn.commit()

        create_tables(conn, feature_columns, X_test)

        existing_count = conn.execute("SELECT COUNT(*) FROM input_data;").fetchone()[0]
        if existing_count == 0 or args.offset > 0:
            inserted = seed_input_data(conn, X_test, n_rows=args.rows, offset=args.offset)
            print(f"Inserted {inserted} rows into input_data (DB: {DB_PATH}).")
        else:
            print(f"input_data already has {existing_count} rows. Use --offset or --reset to add more.")


if __name__ == "__main__":
    main()
