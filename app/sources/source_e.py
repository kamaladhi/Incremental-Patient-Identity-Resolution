"""Provisional adapter for the kickoff-only fifth-source format.

Replace field names/date layout with the exact kickoff specification before submission.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any


def adapt_source_e(row: dict[str, Any]) -> dict[str, Any]:
    full_name = " ".join(str(row.get("patient_name", "")).split())
    registry_id = str(row.get("registry_id", "")).strip()
    record_id = str(row.get("record_id", "")).strip()
    raw_record_date = str(row.get("received_on", "")).strip()
    if not registry_id or not record_id or not full_name or not raw_record_date:
        raise ValueError("source-E requires record_id, registry_id, patient_name, and received_on")
    try:
        normalized_record_date = date.fromisoformat(raw_record_date).isoformat()
    except ValueError as exc:
        raise ValueError("source-E received_on must use YYYY-MM-DD") from exc

    name_parts = full_name.split(" ") if full_name else []
    if len(name_parts) <= 1:
        first_name, last_name = (name_parts[0] if name_parts else None), None
    else:
        first_name, last_name = " ".join(name_parts[:-1]), name_parts[-1]

    raw_dob = str(row.get("birth_date", "")).strip()
    normalized_dob: str | None = None
    if raw_dob:
        try:
            normalized_dob = datetime.strptime(raw_dob, "%m/%d/%Y").date().isoformat()
        except ValueError:
            normalized_dob = raw_dob

    member_ref = str(row.get("member_ref", ""))
    return {
        "record_id": record_id,
        "source_system": "source_e",
        "source_record_id": registry_id,
        "record_date": normalized_record_date,
        "first_name": first_name,
        "last_name": last_name,
        "date_of_birth": normalized_dob,
        "gender": row.get("sex_code"),
        "phone": row.get("mobile_number"),
        "address": row.get("residential_address"),
        "member_number_partial": member_ref[-4:] if member_ref else None,
        "extra_field": row.get("program_id"),
        "raw_payload": dict(row),
    }
