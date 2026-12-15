"""Deterministic normalization for candidate generation and pair features."""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from typing import Any

SOURCE_DATE_FORMATS: dict[str, tuple[str, ...]] = {
    "clinic_a": ("%Y-%m-%d",),
    "lab_b": ("%d/%m/%Y",),
    "pharmacy_c": ("%d-%m-%Y",),
    "clinic_d": ("%Y%m%d",),
}


def normalize_text(value: Any) -> str | None:
    if value is None:
        return None
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    result = " ".join(text.split())
    return result or None


def soundex(value: str | None) -> str | None:
    """Return a compact English Soundex key; keep it as a blocking aid, not identity proof."""
    normalized = normalize_text(value)
    if not normalized:
        return None
    word = normalized.split()[0]
    first = word[0].upper()
    codes = {
        **dict.fromkeys("bfpv", "1"),
        **dict.fromkeys("cgjkqsxz", "2"),
        **dict.fromkeys("dt", "3"),
        "l": "4",
        **dict.fromkeys("mn", "5"),
        "r": "6",
    }
    digits: list[str] = []
    previous = codes.get(word[0], "")
    for char in word[1:]:
        code = codes.get(char, "")
        if code and code != previous:
            digits.append(code)
        previous = code
    return (first + "".join(digits) + "000")[:4]


def normalize_phone(value: Any) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    digits = re.sub(r"\D", "", str(value))
    if not digits:
        return None, None
    canonical = digits[-10:] if len(digits) > 10 else digits
    return canonical, canonical[-7:] if len(canonical) >= 7 else None


def parse_dob(value: Any, source: str) -> tuple[date | None, str]:
    if value is None or not str(value).strip():
        return None, "missing"
    raw = str(value).strip()
    formats = SOURCE_DATE_FORMATS.get(source, ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y%m%d"))
    for fmt in formats:
        try:
            parsed = datetime.strptime(raw, fmt).date()
            if parsed > date.today() or parsed.year < 1900:
                return None, "invalid"
            return parsed, "exact"
        except ValueError:
            continue
    return None, "invalid"


def normalize_record(record: dict[str, Any], normalization_version: str = "norm-v1") -> dict[str, Any]:
    source = str(record.get("source_system", "")).strip().casefold()
    given = normalize_text(record.get("first_name"))
    family = normalize_text(record.get("last_name"))
    full_name = " ".join(part for part in (given, family) if part) or None
    dob, dob_quality = parse_dob(record.get("date_of_birth"), source)
    birth_year: int | None = dob.year if dob else None
    if birth_year is None:
        raw_dob = str(record.get("date_of_birth") or "").strip()
        if re.fullmatch(r"\d{4}", raw_dob):
            parsed_year = int(raw_dob)
            if 1900 <= parsed_year <= date.today().year:
                birth_year = parsed_year
    phone, phone_suffix = normalize_phone(record.get("phone"))
    gender_raw = normalize_text(record.get("gender"))
    gender_map = {
        "f": "F", "female": "F", "woman": "F",
        "m": "M", "male": "M", "man": "M",
        "o": "O", "other": "O", "unknown": None,
    }
    gender = gender_map.get(gender_raw) if gender_raw is not None else None
    member = normalize_text(record.get("member_number_partial"))
    member_suffix = re.sub(r"[^a-z0-9]", "", member or "")[-4:] or None

    return {
        "normalization_version": normalization_version,
        "given_name_norm": given,
        "family_name_norm": family,
        "full_name_norm": full_name,
        "given_key": given[:3] if given else None,
        "family_key": soundex(family),
        "dob": dob,
        "dob_quality": dob_quality,
        "birth_year": birth_year,
        "gender": gender,
        "phone_norm": phone,
        "phone_suffix": phone_suffix,
        "address_norm": normalize_text(record.get("address")),
        "member_suffix": member_suffix,
        "extra_field_norm": normalize_text(record.get("extra_field")),
    }
