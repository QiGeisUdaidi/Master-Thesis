import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from database import database_backend, initialize_database


def main():
    parser = argparse.ArgumentParser(description="Create missing database schema without deleting existing data.")
    parser.add_argument("--apply", action="store_true", help="Apply schema creation. Without this flag, only report the selected backend.")
    args = parser.parse_args()
    backend = database_backend()
    print(f"Selected database backend: {backend}")
    if not args.apply:
        print("Dry run only. Re-run with --apply to create missing tables and indexes.")
        return
    initialize_database()
    print("Database schema is initialized. Existing rows were not reset.")


if __name__ == "__main__":
    main()
