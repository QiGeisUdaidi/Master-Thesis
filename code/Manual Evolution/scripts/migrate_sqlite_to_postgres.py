import argparse
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from database import connect, transaction


TABLES = (
    "evaluator_profiles", "evaluation_sessions", "ratings", "rubric_sessions",
    "rating_summaries", "dimension_results", "factor_ratings",
)


def sqlite_tables(connection):
    return {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def main():
    parser = argparse.ArgumentParser(description="Copy an existing SQLite database to an empty initialized PostgreSQL database.")
    parser.add_argument("--source", type=Path, default=config.DATABASE_PATH)
    parser.add_argument("--apply", action="store_true", help="Write to PostgreSQL. Without this flag only inspect SQLite.")
    args = parser.parse_args()
    source_path = args.source.resolve()
    if not source_path.is_file():
        raise SystemExit(f"SQLite source not found: {source_path}")
    uri = f"file:{source_path.as_posix()}?mode=ro"
    source = sqlite3.connect(uri, uri=True)
    source.row_factory = sqlite3.Row
    try:
        present = sqlite_tables(source)
        missing = [table for table in TABLES if table not in present]
        if missing:
            raise SystemExit("SQLite source is missing tables: " + ", ".join(missing))
        source_counts = {table: source.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] for table in TABLES}
        for table, count in source_counts.items():
            print(f"SQLite {table}: {count}")
        if not args.apply:
            print("Dry run complete. No remote connection was opened and no data was uploaded.")
            return
        if not os.environ.get("DATABASE_URL", "").strip():
            raise SystemExit("DATABASE_URL is required only when using --apply")
        config.DATABASE_URL = os.environ["DATABASE_URL"].strip()
        target = connect()
        try:
            nonempty = {table: target.execute(f'SELECT COUNT(*) AS row_count FROM "{table}"').fetchone()["row_count"] for table in TABLES}
        finally:
            target.close()
        if any(nonempty.values()):
            raise SystemExit("PostgreSQL target is not empty; migration was aborted to prevent duplicates or overwrites.")
        with transaction(immediate=True) as target:
            for table in TABLES:
                columns = [row[1] for row in source.execute(f'PRAGMA table_info("{table}")')]
                rows = source.execute(f'SELECT * FROM "{table}"').fetchall()
                if rows:
                    names = ", ".join(f'"{name}"' for name in columns)
                    placeholders = ", ".join("?" for _ in columns)
                    target.executemany(
                        f'INSERT INTO "{table}" ({names}) VALUES ({placeholders})',
                        [tuple(row[name] for name in columns) for row in rows],
                    )
            target.execute("SELECT setval(pg_get_serial_sequence('ratings', 'id'), COALESCE((SELECT MAX(id) FROM ratings), 1), (SELECT COUNT(*) > 0 FROM ratings))")
        target = connect()
        try:
            target_counts = {table: target.execute(f'SELECT COUNT(*) AS row_count FROM "{table}"').fetchone()["row_count"] for table in TABLES}
        finally:
            target.close()
        if target_counts != source_counts:
            raise SystemExit(f"Count verification failed. Source={source_counts}; target={target_counts}")
        print("Migration completed and table row counts match. Review application behavior before production use.")
    finally:
        source.close()


if __name__ == "__main__":
    main()
