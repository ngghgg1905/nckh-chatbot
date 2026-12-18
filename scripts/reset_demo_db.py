r"""Manual CLI script to reset the demo SQLite database to the clean 100-customer seed state.

Usage:
    .\.venv\Scripts\python.exe scripts/reset_demo_db.py
    .\.venv\Scripts\python.exe scripts/reset_demo_db.py --db-path path/to/custom.db
"""

import argparse
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.customer_store import get_db_path, reset_customer_db


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reset the demo SQLite database from data/seed_customers.json."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional path to SQLite DB (defaults to DB_PATH env var or artifacts/customers.db).",
    )
    args = parser.parse_args()

    target_db = get_db_path(args.db_path)
    total = reset_customer_db(db_path=target_db)
    print(f"Reset complete: {target_db} now contains {total} clean demo customers.")


if __name__ == "__main__":
    main()
