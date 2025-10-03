"""Bootstrap: apply init.sql against a running Postgres instance.

Run after `docker compose up -d` when you need to (re)create schema without
rebuilding the container — e.g. after dropping all tables in development.

Usage:
    python scripts/seed_db.py
"""
import sys
from pathlib import Path

import psycopg2

sys.path.insert(0, str(Path(__file__).parent.parent))
from configs.settings import settings

INIT_SQL = Path(__file__).parent.parent / "docker" / "postgres" / "init.sql"


def main() -> None:
    sql = INIT_SQL.read_text()
    conn = psycopg2.connect(settings.postgres_dsn)
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(sql)
        print("Schema applied successfully.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
