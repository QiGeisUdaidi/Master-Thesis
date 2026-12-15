import argparse
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from database import initialize_database


def count(connection, table):
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] if exists else 0


def main():
    parser = argparse.ArgumentParser(description="Back up and migrate the human-evaluation SQLite database.")
    parser.add_argument("--database", type=Path, default=config.DATABASE_PATH)
    parser.add_argument("--backup-dir", type=Path)
    args = parser.parse_args()
    database_path = args.database.resolve()
    config.DATABASE_URL = ""
    config.DATABASE_PATH = database_path
    if not database_path.is_file():
        raise SystemExit(f"Database not found: {database_path}")
    with sqlite3.connect(database_path) as connection:
        before = {
            "profiles": count(connection, "evaluator_profiles"),
            "legacy_ratings": count(connection, "ratings"),
        }
    backup_dir = (args.backup_dir or (database_path.parent / "backups")).resolve()
    backup_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_path = backup_dir / f"human_evaluation_pre_rubric_v2_{timestamp}.db"
    shutil.copy2(database_path, backup_path)
    initialize_database()
    with sqlite3.connect(database_path) as connection:
        after = {
            "profiles": count(connection, "evaluator_profiles"),
            "legacy_ratings": count(connection, "ratings"),
            "factor_ratings": count(connection, "factor_ratings"),
            "rating_summaries": count(connection, "rating_summaries"),
        }
    if after["profiles"] != before["profiles"] or after["legacy_ratings"] != before["legacy_ratings"]:
        raise SystemExit("Migration verification failed: legacy row counts changed. Restore the backup.")
    print(f"Backup: {backup_path}")
    print(f"Preserved profiles: {after['profiles']}")
    print(f"Preserved legacy_v1 ratings: {after['legacy_ratings']}")
    print(f"Existing V2 summaries: {after['rating_summaries']}")
    print(f"Existing V2 factor rows: {after['factor_ratings']}")


if __name__ == "__main__":
    main()
