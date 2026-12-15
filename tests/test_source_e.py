import csv
from pathlib import Path

import pytest

from app.sources.source_e import adapt_source_e
from data.generate import generate_dataset
from data.generate_late import generate_late_batch
from data.split import split_dataset


def test_source_e_adapter_maps_distinct_schema_to_canonical_record() -> None:
    canonical = adapt_source_e(
        {
            "record_id": "late_1",
            "registry_id": "REG-1",
            "received_on": "2026-02-03",
            "patient_name": "Ananya S Kumar",
            "birth_date": "12/31/1990",
            "sex_code": "F",
            "mobile_number": "+91 9876543210",
            "residential_address": "1 Main Street",
            "member_ref": "MEM-123456",
            "program_id": "BEN-9876",
        }
    )

    assert canonical["source_system"] == "source_e"
    assert canonical["source_record_id"] == "REG-1"
    assert canonical["first_name"] == "Ananya S"
    assert canonical["last_name"] == "Kumar"
    assert canonical["date_of_birth"] == "1990-12-31"
    assert canonical["member_number_partial"] == "3456"
    assert canonical["extra_field"] == "BEN-9876"


def test_source_e_requires_repeatable_record_date_and_source_keys() -> None:
    with pytest.raises(ValueError, match="received_on"):
        adapt_source_e(
            {
                "record_id": "late_1",
                "registry_id": "REG-1",
                "patient_name": "Ananya Kumar",
            }
        )


def test_late_batch_generator_uses_distinct_source_schema_and_separate_truth(tmp_path: Path) -> None:
    generated = tmp_path / "generated"
    splits = tmp_path / "splits"
    truth = tmp_path / "truth"
    late = tmp_path / "late"
    generate_dataset(100, 42, generated)
    split_dataset(
        generated / "records.csv",
        generated / "truth.csv",
        splits,
        truth,
        seed=420,
        corruptions_path=generated / "corruptions.csv",
        cohorts_path=generated / "cohorts.csv",
    )

    summary = generate_late_batch(
        splits / "train_records.csv",
        truth / "train_truth.csv",
        late,
        known_count=5,
        new_count=2,
        seed=3,
    )

    with (late / "source_e_late.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert summary["late_records"] == 7
    assert "patient_name" in rows[0]
    assert "first_name" not in rows[0]
    assert rows[0]["program_id"]
    assert (late / "source_e_truth.csv").exists()
