from datetime import date

import numpy as np

from app.matching.incremental import assign_late_batch


class StubModel:
    threshold = 0.7

    def predict_proba(self, rows):
        return np.full(len(rows), 0.9)


def _record(record_id: str, source: str, first: str, member: str) -> dict:
    return {
        "record_id": record_id,
        "source_system": source,
        "source_record_id": record_id,
        "record_date": "2026-01-01",
        "first_name": first,
        "last_name": "Kumar",
        "date_of_birth": "1990-01-02",
        "gender": "F",
        "phone": "9876543210",
        "address": "1 Main Street",
        "member_number_partial": member,
    }


def test_late_batch_links_records_to_existing_entity_without_changing_its_id() -> None:
    incoming = [_record("late-1", "source_e", "Ananya", "1234")]
    existing = {
        0: [
            {
                **_record("old-1", "clinic_a", "Ananya", "1234"),
                "given_name_norm": "ananya",
                "family_name_norm": "kumar",
                "full_name_norm": "ananya kumar",
                "given_key": "ana",
                "family_key": "K560",
                "dob": date(1990, 1, 2),
                "dob_quality": "exact",
                "birth_year": 1990,
                "gender": "F",
                "phone_norm": "9876543210",
                "phone_suffix": "6543210",
                "address_norm": "1 main street",
                "member_suffix": "1234",
                "existing_entity_id": "entity-42",
            }
        ]
    }

    result = assign_late_batch(incoming, existing, StubModel())

    assert result.assignments == [
        {
            "record_id": "late-1",
            "entity_id": "entity-42",
            "status": "linked_existing",
            "score": 0.9,
        }
    ]
    assert result.candidate_count == 1

