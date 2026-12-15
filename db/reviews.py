"""Database operations for pending match review decisions."""
from __future__ import annotations

import os
from typing import Any

import psycopg
from psycopg.rows import dict_row


def list_pending_reviews(limit: int = 100, dsn: str | None = None) -> list[dict[str, Any]]:
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    dsn = dsn or os.getenv("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is required")
    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        rows = conn.execute(
            """
            SELECT d.decision_id, d.record_a_id, d.record_b_id, d.proposed_score,
                   d.reason_codes, d.created_at, d.model_version,
                   jsonb_build_object(
                       'record_id', a.record_id,
                       'source_system', a.source_system,
                       'source_record_id', a.source_record_id,
                       'record_date', a.record_date,
                       'fields', a.raw_payload
                   ) AS record_a,
                   CASE WHEN b.record_id IS NULL THEN NULL ELSE jsonb_build_object(
                       'record_id', b.record_id,
                       'source_system', b.source_system,
                       'source_record_id', b.source_record_id,
                       'record_date', b.record_date,
                       'fields', b.raw_payload
                   ) END AS record_b
            FROM match_decision AS d
            LEFT JOIN source_record AS a ON a.record_id = d.record_a_id
            LEFT JOIN source_record AS b ON b.record_id = d.record_b_id
            WHERE d.decision_status = 'pending'
            ORDER BY d.created_at, d.decision_id
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def resolve_review(
    decision_id: int,
    action: str,
    actor: str = "reviewer",
    dsn: str | None = None,
) -> dict[str, Any]:
    if action not in {"accept", "reject"}:
        raise ValueError("action must be accept or reject")
    dsn = dsn or os.getenv("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is required")

    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        decision = conn.execute(
            """
            SELECT decision_id, record_a_id, record_b_id, decision_status, model_version
            FROM match_decision
            WHERE decision_id = %s
            FOR UPDATE
            """,
            (decision_id,),
        ).fetchone()
        if decision is None:
            raise LookupError("review item not found")
        if decision["decision_status"] != "pending":
            raise ValueError("review item has already been resolved")

        entity_from = None
        entity_to = None
        if action == "accept":
            record_ids = [
                value for value in (decision["record_a_id"], decision["record_b_id"])
                if value is not None
            ]
            if not record_ids:
                raise ValueError("review item is not linked to a record pair")
            links = conn.execute(
                """
                SELECT record_id, entity_id
                FROM record_entity_link
                WHERE active AND record_id = ANY(%s)
                FOR UPDATE
                """,
                (record_ids,),
            ).fetchall()
            entity_by_record = {row["record_id"]: row["entity_id"] for row in links}
            if len(entity_by_record) != len(set(record_ids)):
                raise ValueError("one or more review records do not have an active entity link")
            entities = sorted(set(entity_by_record.values()))
            entity_from = entities[0]
            entity_to = entities[-1]
            if len(entities) > 1:
                moved_links = conn.execute(
                    """
                    UPDATE record_entity_link
                    SET active = false
                    WHERE active AND entity_id = %s
                    RETURNING record_id, match_score
                    """,
                    (entity_to,),
                ).fetchall()
                with conn.cursor() as cursor:
                    cursor.executemany(
                        """INSERT INTO record_entity_link
                               (record_id, entity_id, match_score, decision_method, model_version)
                           VALUES (%s, %s, %s, 'human_review_merge', %s)""",
                        [
                            (row["record_id"], entity_from, row["match_score"], decision["model_version"])
                            for row in moved_links
                        ],
                    )
                conn.execute(
                    """
                    UPDATE patient_entity
                    SET entity_status = 'merged'
                    WHERE entity_id = %s
                    """,
                    (entity_to,),
                )

        status = "accepted" if action == "accept" else "rejected"
        conn.execute(
            """
            UPDATE match_decision
            SET decision_status = %s,
                actor = %s,
                entity_from_id = %s,
                entity_to_id = %s,
                resolved_at = now()
            WHERE decision_id = %s
            """,
            (status, actor, entity_from, entity_to, decision_id),
        )
    return {
        "decision_id": decision_id,
        "status": status,
        "entity_from_id": entity_from,
        "entity_to_id": entity_to,
    }

