from datetime import date

from app.matching.normalize import normalize_phone, normalize_record, parse_dob, soundex


def test_source_specific_dob_formats_are_parsed() -> None:
    parsed, quality = parse_dob("31/12/1990", "lab_b")

    assert parsed == date(1990, 12, 31)
    assert quality == "exact"


def test_ambiguous_source_date_is_not_guessed() -> None:
    parsed, quality = parse_dob("31/12/1990", "clinic_a")

    assert parsed is None
    assert quality == "invalid"


def test_phone_normalization_removes_prefix_and_punctuation() -> None:
    phone, suffix = normalize_phone("+91-98765-43210")

    assert phone == "9876543210"
    assert suffix == "6543210"


def test_missing_values_do_not_become_agreement_evidence() -> None:
    normalized = normalize_record(
        {
            "source_system": "clinic_a",
            "first_name": None,
            "last_name": "",
            "date_of_birth": "",
            "phone": "",
            "address": None,
            "member_number_partial": None,
        }
    )

    assert normalized["full_name_norm"] is None
    assert normalized["dob"] is None
    assert normalized["dob_quality"] == "missing"
    assert normalized["phone_suffix"] is None


def test_soundex_is_deterministic() -> None:
    assert soundex("Kumar") == soundex("Kumarr")
