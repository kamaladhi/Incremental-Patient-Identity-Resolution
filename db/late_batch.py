"""Transactional persistence for provisional source-E late-batch linking."""
from __future__ import annotations

import os
from datetime import date
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from app.matching.incremental import assign_late_batch
from app.matching.model import PairModel
from app.matching.normalize import normalize_record
from app.sources.source_e import adapt_source_e
from db.candidates import fetch_linked_candidates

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


def process_source_e_late_batch(
    raw_rows: list[dict[str, Any]],
    model: PairModel,
    dsn: str | None = None,
) -> dict[str, Any]:
    if not raw_rows:
        raise ValueError("late batch cannot be empty")
    dsn = dsn or os.getenv("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is required")

    canonical_rows = [adapt_source_e(row) for row in raw_rows]
    source_ids = [row["source_record_id"] for row in canonical_rows]
    if any(not value for value in source_ids) or len(set(source_ids)) != len(source_ids):
        raise ValueError("source-E registry IDs must be nonempty and unique within the batch")

    with psycopg.connect(dsn) as conn:
        existing_assignments = _existing_assignments(conn, source_ids)
        new_rows = [
            row for row in canonical_rows if row["source_record_id"] not in existing_assignments
        ]
        if not new_rows:
            return {
                "records": len(canonical_rows),
                "already_processed": len(canonical_rows),
                "assignments": [
                    {
                        "record_id": row["record_id"],
                        "entity_id": existing_assignments[row["source_record_id"]],
                        "status": "already_processed",
                    }
                    for row in canonical_rows
                ],
                "review_cases": [],
                "candidate_count": 0,
            }

        normalized_new = [normalize_record(row) for row in new_rows]
        existing_candidates: dict[int, list[dict[str, Any]]] = {}
        for index, normalized in enumerate(normalized_new):
            existing_candidates[index] = fetch_linked_candidates(conn, normalized)

        match_result = assign_late_batch(
            new_rows,
            existing_candidates,
            model,
        )
        record_ids = _insert_source_rows(conn, new_rows)
        _insert_normalized_rows(conn, new_rows, record_ids)

        provisional_tokens = {
            item["entity_id"]
            for item in match_result.assignments
            if item["status"] != "linked_existing"
        }
        entity_ids_by_token: dict[str, int] = {}
        with conn.cursor() as cursor:
            for token in sorted(provisional_tokens):
                cursor.execute(
                    "INSERT INTO patient_entity DEFAULT VALUES RETURNING entity_id"
                )
                entity_ids_by_token[token] = int(cursor.fetchone()[0])

            link_rows = []
            for item in match_result.assignments:
                db_record_id = record_ids[item["record_id"]]
                entity_id = (
                    int(item["entity_id"])
                    if item["status"] == "linked_existing"
                    else entity_ids_by_token[item["entity_id"]]
                )
                link_rows.append(
                    (
                        db_record_id,
                        entity_id,
                        float(item["score"]),
                        "incremental_source_e",
                        model.version,
                    )
                )
            cursor.executemany(
                """
                INSERT INTO record_entity_link
                    (record_id, entity_id, match_score, decision_method, model_version)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (record_id) WHERE active DO NOTHING
                """,
                link_rows,
            )
            _insert_review_events(cursor, match_result.review_cases, record_ids, model.version)

        assignments = []
        for row in canonical_rows:
            if row["source_record_id"] in existing_assignments:
                assignments.append(
                    {
                        "record_id": row["record_id"],
                        "entity_id": existing_assignments[row["source_record_id"]],
                        "status": "already_processed",
                    }
                )
        assignments.extend(
            {
                **item,
                "entity_id": (
                    str(item["entity_id"])
                    if item["status"] == "linked_existing"
                    else str(entity_ids_by_token[item["entity_id"]])
                ),
            }
            for item in match_result.assignments
        )
        return {
            "records": len(canonical_rows),
            "already_processed": len(existing_assignments),
            "assignments": assignments,
            "review_cases": match_result.review_cases,
            "candidate_count": match_result.candidate_count,
        }


def _existing_assignments(
    conn: psycopg.Connection, source_ids: list[str]
) -> dict[str, str]:
    with conn.cursor() as cursor:
        cursor.execute(
            """
            SELECT s.source_record_id, l.entity_id::text
            FROM source_record AS s
            JOIN record_entity_link AS l
              ON l.record_id = s.record_id AND l.active
            WHERE s.source_system = 'source_e'
              AND s.source_record_id = ANY(%s)
            """,
            (source_ids,),
        )
        return {source_id: entity_id for source_id, entity_id in cursor.fetchall()}


def _insert_source_rows(
    conn: psycopg.Connection, rows: list[dict[str, Any]]
) -> dict[str, int]:
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO source_record
                (source_system, source_record_id, raw_payload, record_date)
            VALUES ('source_e', %s, %s, %s)
            ON CONFLICT (source_system, source_record_id) DO NOTHING
            """,
            [
                (
                    row["source_record_id"],
                    Jsonb(row.get("raw_payload", row)),
                    date.fromisoformat(row["record_date"]),
                )
                for row in rows
            ],
        )
        cursor.execute(
            """
            CREATE TEMP TABLE requested_late_ids
                (source_record_id TEXT PRIMARY KEY) ON COMMIT DROP
            """
        )
        cursor.executemany(
            "INSERT INTO requested_late_ids VALUES (%s)",
            [(row["source_record_id"],) for row in rows],
        )
        cursor.execute(
            """
            SELECT s.source_record_id, s.record_id
            FROM source_record AS s
            JOIN requested_late_ids AS r USING (source_record_id)
            WHERE s.source_system = 'source_e'
            """
        )
        result = {source_id: int(record_id) for source_id, record_id in cursor.fetchall()}
    if len(result) != len(rows):
        raise RuntimeError("failed to resolve all source-E record IDs after ingestion")
    return {row["record_id"]: result[row["source_record_id"]] for row in rows}


def _insert_normalized_rows(
    conn: psycopg.Connection,
    rows: list[dict[str, Any]],
    database_record_ids: dict[str, int],
) -> None:
    columns = ", ".join(NORMALIZED_COLUMNS)
    placeholders = ", ".join(["%s"] * (len(NORMALIZED_COLUMNS) + 1))
    with conn.cursor() as cursor:
        values = []
        for row in rows:
            normalized = normalize_record(row)
            values.append(
                (database_record_ids[row["record_id"]],)
                + tuple(normalized[column] for column in NORMALIZED_COLUMNS)
            )
        cursor.executemany(
            f"""
            INSERT INTO normalized_record (record_id, {columns})
            VALUES ({placeholders})
            ON CONFLICT (record_id) DO NOTHING
            """,
            values,
        )


def _insert_review_events(
    cursor: psycopg.Cursor,
    reviews: list[dict[str, Any]],
    database_record_ids: dict[str, int],
    model_version: str,
) -> None:
    for review in reviews:
        record_a = str(review.get("record_a", ""))
        record_b = str(review.get("record_b", ""))
        record_a_id = database_record_ids.get(record_a)
        record_b_id = database_record_ids.get(record_b)
        if record_a_id is None and record_a.isdigit():
            record_a_id = int(record_a)
        if record_b_id is None and record_b.isdigit():
            record_b_id = int(record_b)
        if record_a_id is not None and record_a_id == record_b_id:
            record_b_id = None
        cursor.execute(
            """
            INSERT INTO match_decision
                (record_a_id, record_b_id, proposed_score, reason_codes,
                 decision_status, actor, model_version)
            VALUES (%s, %s, %s, %s, 'pending', 'system', %s)
            """,
            (
                record_a_id,
                record_b_id,
                review.get("score"),
                review.get("reason_codes", []),
                model_version,
            ),
        )

