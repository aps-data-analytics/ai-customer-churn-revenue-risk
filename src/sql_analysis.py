"""Load the synthetic data into SQLite and run every query in sql/queries.sql."""
import re
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "synthetic_subscriptions.csv"
DB_PATH = ROOT / "data" / "subscriptions.db"
SQL_PATH = ROOT / "sql" / "queries.sql"
TABLE_DIR = ROOT / "outputs" / "tables"


def parse_queries(sql_text: str) -> dict[str, str]:
    parts = re.split(r"--\s*name:\s*(\w+)\s*\n", sql_text)
    # parts = [preamble, name1, query1, name2, query2, ...]
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def main() -> dict[str, pd.DataFrame]:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("customers", conn, if_exists="replace", index=False)
        results = {}
        for name, query in parse_queries(SQL_PATH.read_text()).items():
            result = pd.read_sql_query(query, conn)
            result.to_csv(TABLE_DIR / f"sql_{name}.csv", index=False)
            results[name] = result
            print(f"\n=== {name} ===")
            print(result.to_string(index=False))
    print(f"\nSQLite database: {DB_PATH}")
    return results


if __name__ == "__main__":
    main()
