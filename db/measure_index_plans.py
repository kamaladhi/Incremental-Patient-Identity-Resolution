"""Capture indexed-candidate query plans before and after candidate indexes."""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from db.candidates import candidate_predicate

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_INDEXES = {
    "ix_norm_phone_birth_year",
    "ix_norm_family_birth_year",
    "ix_norm_dob_given_key",
    "ix_norm_member_family",
    "ix_norm_given_initial_family_birth_year",
}


def _candidate_query(normalized: dict[str, Any]) -> tuple[str, list[Any]]:
    clauses, params = candidate_predicate(normalized)
    if not clauses:
        raise RuntimeError("sample record has no usable candidate blocking keys")
    query = f"""SELECT n.record_id
        FROM normalized_record AS n
        JOIN source_record AS s USING (record_id)
        JOIN record_entity_link AS l
          ON l.record_id = n.record_id AND l.active
        WHERE ({' OR '.join(clauses)})"""
    return query, params


def _explain(cursor: psycopg.Cursor, query: str, params: list[Any]) -> Any:
    cursor.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + query, params)
    row = cursor.fetchone()
    if row is None:
        raise RuntimeError("EXPLAIN returned no rows")
    return row["QUERY PLAN"] if isinstance(row, dict) else row[0]


def capture_plans(dsn: str, output: Path) -> dict[str, Any]:
    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        existing = {
            row["indexname"]
            for row in conn.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = 'public'"
            ).fetchall()
        }
        already_present = sorted(CANDIDATE_INDEXES & existing)
        if already_present:
            raise RuntimeError(
                "candidate indexes already exist; capture plans on a populated database "
                "before running db.create_indexes: " + ", ".join(already_present)
            )

        sample = conn.execute(
            """SELECT phone_suffix, family_key, given_key, given_name_norm,
                      dob, birth_year, member_suffix
               FROM normalized_record
               WHERE phone_suffix IS NOT NULL OR family_key IS NOT NULL
                  OR given_key IS NOT NULL OR member_suffix IS NOT NULL
               ORDER BY record_id
               LIMIT 1"""
        ).fetchone()
        if sample is None:
            raise RuntimeError("normalized_record has no usable rows")
        query, params = _candidate_query(sample)

        conn.execute("ANALYZE normalized_record")
        conn.execute("ANALYZE source_record")
        conn.execute("ANALYZE record_entity_link")
        before = _explain(conn.cursor(), query, params)

        index_sql = (ROOT / "db" / "indexes.sql").read_text(encoding="utf-8")
        conn.execute(index_sql)
        conn.execute("ANALYZE normalized_record")
        after = _explain(conn.cursor(), query, params)

    report = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_query": query,
        "sample_blocking_values": {
            key: value.isoformat() if hasattr(value, "isoformat") else value
            for key, value in sample.items()
        },
        "indexes": sorted(CANDIDATE_INDEXES),
        "before": before,
        "after": after,
        "note": "Use actual plan nodes and buffers; sequential scans can be reasonable on small tables.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/candidate_index_plans.json"))
    args = parser.parse_args()
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise SystemExit("DATABASE_URL is required")
    report = capture_plans(dsn, args.output)
    print(f"Saved before/after plans to {args.output}")
    print(json.dumps({"indexes": report["indexes"], "sample_blocking_values": report["sample_blocking_values"]}, indent=2))


if __name__ == "__main__":
    main()
