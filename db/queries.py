"""Read-only entity and export queries used by the API."""
from __future__ import annotations

import csv
import io
import os
from collections.abc import Iterator
from typing import Any

import psycopg
from psycopg.rows import dict_row


def _dsn(dsn: str | None = None) -> str:
    value = dsn or os.getenv("DATABASE_URL")
    if not value:
        raise RuntimeError("DATABASE_URL is required")
    return value


def fetch_entity(entity_id: int, dsn: str | None = None) -> dict[str, Any] | None:
    if entity_id < 1:
        raise ValueError("entity_id must be positive")
    with psycopg.connect(_dsn(dsn), row_factory=dict_row) as conn:
        entity = conn.execute(
            """SELECT entity_id, entity_status, created_at
               FROM patient_entity WHERE entity_id = %s""",
            (entity_id,),
        ).fetchone()
        if entity is None:
            return None
        records = conn.execute(
            """SELECT s.record_id, s.source_system, s.source_record_id,
                      s.record_date, s.raw_payload, l.match_score,
                      l.decision_method, l.model_version, l.linked_at
               FROM record_entity_link AS l
               JOIN source_record AS s USING (record_id)
               WHERE l.active AND l.entity_id = %s
               ORDER BY s.record_date, s.source_system, s.source_record_id""",
            (entity_id,),
        ).fetchall()
    return {**dict(entity), "records": [dict(record) for record in records]}


def stream_active_assignments(dsn: str | None = None) -> Iterator[str]:
    """Yield CSV output in chunks without materializing the full export."""
    with psycopg.connect(_dsn(dsn)) as conn:
        with conn.cursor(name="active_assignment_export") as cursor:
            cursor.execute(
                """SELECT s.record_id, s.source_system, s.source_record_id,
                          l.entity_id, l.match_score, l.decision_method,
                          l.model_version, l.linked_at
                   FROM record_entity_link AS l
                   JOIN source_record AS s USING (record_id)
                   WHERE l.active
                   ORDER BY l.entity_id, s.record_id"""
            )
            output = io.StringIO(newline="")
            writer = csv.writer(output)
            writer.writerow(
                (
                    "record_id",
                    "source_system",
                    "source_record_id",
                    "entity_id",
                    "match_score",
                    "decision_method",
                    "model_version",
                    "linked_at",
                )
            )
            yield output.getvalue()
            output.seek(0)
            output.truncate(0)

            while rows := cursor.fetchmany(1000):
                writer.writerows(rows)
                yield output.getvalue()
                output.seek(0)
                output.truncate(0)
