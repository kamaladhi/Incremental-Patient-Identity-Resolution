"""Apply the PostgreSQL schema. DATABASE_URL must be set in the environment."""
from __future__ import annotations

import os
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise SystemExit("DATABASE_URL is required; copy .env.example and export it in your shell")
    schema_sql = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(dsn) as conn:
        conn.execute(schema_sql)
    print("PostgreSQL schema applied.")


if __name__ == "__main__":
    main()
