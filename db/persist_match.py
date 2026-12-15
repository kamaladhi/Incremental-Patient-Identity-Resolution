"""Persist an initial batch's assignments and audit events atomically."""
from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

import psycopg

from data.load import load_records


def persist_match_result(
    records: list[dict[str, Any]],
    assignments: list[str],
    accepted_edges: list[dict[str, Any]],
    review_cases: list[dict[str, Any]],
    model_version: str,
    dsn: str | None = None,
) -> dict[str, Any]:
    """Store canonical rows, links, and match events in one idempotent transaction.

    Existing all-linked batches are returned as-is. A partially linked batch is
    rejected so an initial batch cannot silently overwrite prior entity choices;
    late records use the dedicated incremental path.
    """
    if not records or len(records) != len(assignments):
        raise ValueError("records and assignments must be nonempty and have equal lengths")
    dsn = dsn or os.getenv("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is required")

    record_keys = [(row["source_system"], row["source_record_id"]) for row in records]
    record_ids = [str(row["record_id"]) for row in records]
    input_index_by_record_id = {record_id: index for index, record_id in enumerate(record_ids)}
    if len(set(record_keys)) != len(record_keys) or len(set(record_ids)) != len(record_ids):
        raise ValueError("record IDs and source-system/source-record IDs must be unique")

    preexisting_assignments = _find_active_assignments(dsn, record_keys)
    if preexisting_assignments:
        if len(preexisting_assignments) != len(records):
            raise ValueError(
                "batch mixes linked and unlinked records; use the late-batch path"
            )
        return {
            "persisted": True,
            "already_persisted": True,
            "assignments": {
                str(record["record_id"]): preexisting_assignments[key]
                for record, key in zip(records, record_keys)
            },
            "entity_count": len(set(preexisting_assignments.values())),
            "review_count": 0,
        }

    members: dict[str, list[int]] = defaultdict(list)
    for index, group_token in enumerate(assignments):
        members[str(group_token)].append(index)

    with psycopg.connect(dsn) as conn:
        load_records(dsn, records, connection=conn)
        with conn.cursor() as cursor:
            cursor.execute(
                """CREATE TEMP TABLE requested_batch_records (
                       record_id BIGINT PRIMARY KEY,
                       group_token TEXT NOT NULL,
                       match_score REAL NOT NULL
                   ) ON COMMIT DROP"""
            )
            cursor.execute(
                """CREATE TEMP TABLE requested_batch_keys (
                       source_system TEXT NOT NULL,
                       source_record_id TEXT NOT NULL,
                       PRIMARY KEY (source_system, source_record_id)
                   ) ON COMMIT DROP"""
            )
            cursor.executemany(
                "INSERT INTO requested_batch_keys VALUES (%s, %s)", record_keys
            )
            cursor.execute(
                """SELECT s.record_id, s.source_system, s.source_record_id,
                          l.entity_id::text
                   FROM source_record AS s
                   JOIN requested_batch_keys AS r
                     USING (source_system, source_record_id)
                   LEFT JOIN record_entity_link AS l
                     ON l.record_id = s.record_id AND l.active"""
            )
            stored_rows = cursor.fetchall()
            if len(stored_rows) != len(records):
                raise RuntimeError("not all input records were persisted")
            existing_by_key = {
                (source, source_record_id): entity_id
                for _, source, source_record_id, entity_id in stored_rows
                if entity_id is not None
            }
            if existing_by_key:
                if len(existing_by_key) != len(records):
                    raise ValueError(
                        "batch mixes linked and unlinked records; use the late-batch path"
                    )
                existing_assignments = {
                    str(record["record_id"]): existing_by_key[key]
                    for record, key in zip(records, record_keys)
                }
                return {
                    "persisted": True,
                    "already_persisted": True,
                    "assignments": existing_assignments,
                    "entity_count": len(set(existing_assignments.values())),
                    "review_count": 0,
                }

            id_by_key = {
                (source, source_record_id): int(db_record_id)
                for db_record_id, source, source_record_id, _ in stored_rows
            }
            best_score: dict[int, float] = defaultdict(float)
            for edge in accepted_edges:
                score = float(edge["score"])
                for record_id in (str(edge.get("record_a", "")), str(edge.get("record_b", ""))):
                    if record_id in input_index_by_record_id:
                        index = input_index_by_record_id[record_id]
                        key = record_keys[index]
                        db_record_id = id_by_key[key]
                        best_score[db_record_id] = max(best_score[db_record_id], score)

            cursor.executemany(
                "INSERT INTO requested_batch_records VALUES (%s, %s, %s)",
                [
                    (id_by_key[key], str(assignments[index]), best_score[id_by_key[key]])
                    for index, key in enumerate(record_keys)
                ],
            )
            cursor.execute(
                """CREATE TEMP TABLE requested_batch_groups (
                       group_token TEXT PRIMARY KEY,
                       entity_id BIGINT
                   ) ON COMMIT DROP"""
            )
            cursor.executemany(
                "INSERT INTO requested_batch_groups (group_token) VALUES (%s)",
                [(group_token,) for group_token in members],
            )
            cursor.execute(
                """UPDATE requested_batch_groups
                   SET entity_id = nextval(pg_get_serial_sequence('patient_entity', 'entity_id'))"""
            )
            cursor.execute(
                """INSERT INTO patient_entity (entity_id)
                   SELECT entity_id FROM requested_batch_groups"""
            )
            cursor.execute(
                """INSERT INTO record_entity_link
                       (record_id, entity_id, match_score, decision_method, model_version)
                   SELECT r.record_id, g.entity_id, r.match_score, 'batch_match', %s
                   FROM requested_batch_records AS r
                   JOIN requested_batch_groups AS g USING (group_token)""",
                (model_version,),
            )
            cursor.execute(
                """SELECT r.record_id::text, g.entity_id::text
                   FROM requested_batch_records AS r
                   JOIN requested_batch_groups AS g USING (group_token)"""
            )
            record_db_id = {
                str(record["record_id"]): id_by_key[key]
                for record, key in zip(records, record_keys)
            }
            canonical_id_by_db_id = {
                str(db_id): record_id for record_id, db_id in record_db_id.items()
            }
            persisted_assignments = {
                canonical_id_by_db_id[db_record_id]: entity_id
                for db_record_id, entity_id in cursor.fetchall()
            }
            _insert_events(
                cursor,
                accepted_edges,
                review_cases,
                record_db_id,
                persisted_assignments,
                model_version,
            )

    return {
        "persisted": True,
        "already_persisted": False,
        "assignments": persisted_assignments,
        "entity_count": len(set(persisted_assignments.values())),
        "review_count": len(review_cases),
    }


def _find_active_assignments(
    dsn: str,
    record_keys: list[tuple[str, str]],
) -> dict[tuple[str, str], str]:
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """CREATE TEMP TABLE requested_batch_keys (
                       source_system TEXT NOT NULL,
                       source_record_id TEXT NOT NULL,
                       PRIMARY KEY (source_system, source_record_id)
                   ) ON COMMIT DROP"""
            )
            cursor.executemany(
                "INSERT INTO requested_batch_keys VALUES (%s, %s)", record_keys
            )
            cursor.execute(
                """SELECT s.source_system, s.source_record_id, l.entity_id::text
                   FROM source_record AS s
                   JOIN requested_batch_keys AS r
                     USING (source_system, source_record_id)
                   JOIN record_entity_link AS l
                     ON l.record_id = s.record_id AND l.active"""
            )
            return {
                (source, source_record_id): entity_id
                for source, source_record_id, entity_id in cursor.fetchall()
            }


def _insert_events(
    cursor: psycopg.Cursor,
    accepted_edges: list[dict[str, Any]],
    review_cases: list[dict[str, Any]],
    record_db_id: dict[str, int],
    entity_by_record: dict[str, str],
    model_version: str,
) -> None:
    accepted_values = []
    for edge in accepted_edges:
        left, right = str(edge.get("record_a", "")), str(edge.get("record_b", ""))
        if left not in record_db_id or right not in record_db_id:
            continue
        entity_id = int(entity_by_record[left])
        accepted_values.append(
            (
                record_db_id[left],
                record_db_id[right],
                entity_id,
                entity_id,
                float(edge["score"]),
                edge.get("reason_codes", []),
                model_version,
            )
        )
    if accepted_values:
        cursor.executemany(
            """INSERT INTO match_decision
                   (record_a_id, record_b_id, entity_from_id, entity_to_id,
                    proposed_score, reason_codes, decision_status, actor,
                    model_version, resolved_at)
               VALUES (%s, %s, %s, %s, %s, %s, 'accepted', 'system', %s, now())""",
            accepted_values,
        )

    review_values = []
    for review in review_cases:
        left, right = str(review.get("record_a", "")), str(review.get("record_b", ""))
        if left not in record_db_id or right not in record_db_id:
            continue
        review_values.append(
            (
                record_db_id[left],
                record_db_id[right],
                float(review.get("score", 0.0)),
                review.get("reason_codes", []),
                model_version,
            )
        )
    if review_values:
        cursor.executemany(
            """INSERT INTO match_decision
                   (record_a_id, record_b_id, proposed_score, reason_codes,
                    decision_status, actor, model_version)
               VALUES (%s, %s, %s, %s, 'pending', 'system', %s)""",
            review_values,
        )
