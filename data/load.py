"""Load matcher-visible split records into PostgreSQL; truth files are never read."""
from __future__ import annotations

import argparse
import csv
import os
from datetime import date
from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from app.matching.normalize import normalize_record

ROOT = Path(__file__).resolve().parents[1]
NORMALIZED_COLUMNS = (
    "normalization_version",
    "given_name_norm",
    "family_name_norm",
    "full_name_norm",
    "given_key",
    "family_key",
    "dob",
    "dob_quality",
    "birth_year",
    "gender",
    "phone_norm",
    "phone_suffix",
    "address_norm",
    "member_suffix",
    "extra_field_norm",
)


def read_records(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_records(
    dsn: str,
    records: list[dict[str, str]],
    connection: psycopg.Connection | None = None,
) -> int:
    if not records:
        return 0

    if connection is not None:
        return _load_records_on_connection(connection, records)
    with psycopg.connect(dsn) as conn:
        return _load_records_on_connection(conn, records)


def _load_records_on_connection(
    conn: psycopg.Connection,
    records: list[dict[str, str]],
) -> int:
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO source_record
                (source_system, source_record_id, raw_payload, record_date)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (source_system, source_record_id) DO NOTHING
            """,
            [
                (
                    row["source_system"],
                    row["source_record_id"],
                    Jsonb(row),
                    date.fromisoformat(row["record_date"]),
                )
                for row in records
            ],
        )

        ids_by_key = _fetch_ids(cur, records)

        normalized_rows: list[tuple[Any, ...]] = []
        for row in records:
            record_id = ids_by_key[(row["source_system"], row["source_record_id"])]
            normalized = normalize_record(row)
            normalized_rows.append(
                (record_id,) + tuple(normalized[column] for column in NORMALIZED_COLUMNS)
            )

        columns = ", ".join(NORMALIZED_COLUMNS)
        placeholders = ", ".join(["%s"] * (len(NORMALIZED_COLUMNS) + 1))
        update_set = ", ".join(
            f"{column} = EXCLUDED.{column}" for column in NORMALIZED_COLUMNS
        )
        cur.executemany(
            f"""
            INSERT INTO normalized_record (record_id, {columns})
            VALUES ({placeholders})
            ON CONFLICT (record_id) DO UPDATE SET {update_set}, normalized_at = now()
            """,
            normalized_rows,
        )
    return len(records)


def _fetch_ids(cur: psycopg.Cursor, records: list[dict[str, str]]) -> dict[tuple[str, str], int]:
    # Use a temporary table to avoid parameter limits for the full 200k dataset.
    cur.execute(
        "CREATE TEMP TABLE requested_source_ids "
        "(source_system TEXT NOT NULL, source_record_id TEXT NOT NULL) ON COMMIT DROP"
    )
    cur.executemany(
        "INSERT INTO requested_source_ids VALUES (%s, %s)",
        [(row["source_system"], row["source_record_id"]) for row in records],
    )
    cur.execute(
        """
        SELECT s.record_id, s.source_system, s.source_record_id
        FROM source_record AS s
        JOIN requested_source_ids AS r USING (source_system, source_record_id)
        """
    )
    return {
        (source, source_id): record_id
        for record_id, source, source_id in cur.fetchall()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "dev", "test", "all"), default="all")
    parser.add_argument("--input", type=Path, default=Path("data/splits"))
    args = parser.parse_args()
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise SystemExit("DATABASE_URL is required")
    selected = ("train", "dev", "test") if args.split == "all" else (args.split,)
    total = 0
    for name in selected:
        path = args.input / f"{name}_records.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path}; generate and split data first")
        count = load_records(dsn, read_records(path))
        print(f"Loaded {count} {name} records")
        total += count
    print(f"Total processed: {total}")


if __name__ == "__main__":
    main()
