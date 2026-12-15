"""Indexed PostgreSQL candidate retrieval for incremental matching."""
from __future__ import annotations

from typing import Any

import psycopg
from psycopg.rows import dict_row


def candidate_predicate(normalized: dict[str, Any]) -> tuple[list[str], list[Any]]:
    """Build the exact SQL predicates corresponding to in-memory blocking passes."""
    clauses: list[str] = []
    params: list[Any] = []

    if normalized.get("phone_suffix") and normalized.get("birth_year"):
        clauses.append("(n.phone_suffix = %s AND n.birth_year = %s)")
        params.extend((normalized["phone_suffix"], normalized["birth_year"]))
    if normalized.get("family_key") and normalized.get("birth_year"):
        clauses.append("(n.family_key = %s AND n.birth_year = %s)")
        params.extend((normalized["family_key"], normalized["birth_year"]))
    if normalized.get("dob") and normalized.get("given_key"):
        clauses.append("(n.dob = %s AND n.given_key = %s)")
        params.extend((normalized["dob"], normalized["given_key"]))
    if normalized.get("member_suffix") and normalized.get("family_key"):
        clauses.append("(n.member_suffix = %s AND n.family_key = %s)")
        params.extend((normalized["member_suffix"], normalized["family_key"]))
    given_name = normalized.get("given_name_norm")
    if given_name and normalized.get("family_key") and normalized.get("birth_year"):
        clauses.append(
            "(left(n.given_name_norm, 1) = %s AND n.family_key = %s AND n.birth_year = %s)"
        )
        params.extend((given_name[:1], normalized["family_key"], normalized["birth_year"]))
    return clauses, params


def fetch_linked_candidates(
    conn: psycopg.Connection,
    normalized: dict[str, Any],
) -> list[dict[str, Any]]:
    """Retrieve already-linked history using the same exact blocking passes."""
    clauses, params = candidate_predicate(normalized)
    if not clauses:
        return []

    query = f"""
        SELECT
            n.record_id::text AS record_id,
            s.source_system,
            s.source_record_id,
            s.record_date,
            n.given_name_norm,
            n.family_name_norm,
            n.full_name_norm,
            n.given_key,
            n.family_key,
            n.dob,
            n.dob_quality,
            n.birth_year,
            n.gender,
            n.phone_norm,
            n.phone_suffix,
            n.address_norm,
            n.member_suffix,
            n.extra_field_norm,
            l.entity_id::text AS existing_entity_id
        FROM normalized_record AS n
        JOIN source_record AS s USING (record_id)
        JOIN record_entity_link AS l
          ON l.record_id = n.record_id AND l.active
        WHERE ({' OR '.join(clauses)})
    """
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(query, params)
        rows = cursor.fetchall()
    # An OR across multiple passes can return each history record only once, but
    # keep deduplication explicit so later query changes cannot duplicate evidence.
    by_record_id = {row["record_id"]: row for row in rows}
    return list(by_record_id.values())

