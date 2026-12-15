"""Apply candidate-retrieval indexes after loading representative rows."""
from __future__ import annotations

import os
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise SystemExit("DATABASE_URL is required")
    sql = (ROOT / "db" / "indexes.sql").read_text(encoding="utf-8")
    with psycopg.connect(dsn) as conn:
        conn.execute(sql)
    print("Candidate-retrieval indexes applied.")


if __name__ == "__main__":
    main()
