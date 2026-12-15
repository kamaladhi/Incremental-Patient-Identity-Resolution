"""Pairwise comparison features derived only from source records."""
from __future__ import annotations

from datetime import date
from typing import Any

from rapidfuzz.fuzz import ratio

NICKNAMES = {
    "aarav": {"aru", "aav"},
    "aditya": {"adi", "adit"},
    "ananya": {"anu", "ana"},
    "arjun": {"arju", "aj"},
    "diya": {"di", "dia"},
    "ishaan": {"ishu", "ish"},
    "kavya": {"kavi", "kav"},
    "meera": {"miri", "meeru"},
    "neha": {"neh", "nehu"},
    "priya": {"piyu", "pri"},
    "rahul": {"rahu", "rul"},
    "rohan": {"roh", "ro"},
    "saanvi": {"sanu", "sanvi"},
    "vihaan": {"vihu", "vih"},
    "vikram": {"vik", "vicky"},
}


def _similarity(left: str | None, right: str | None) -> float:
    if not left or not right:
        return 0.0
    return ratio(left, right) / 100.0


def _date_distance(left: date | None, right: date | None) -> int:
    if left is None or right is None:
        return 100_000
    return abs((left - right).days)


def pair_features(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float]:
    given_l, given_r = left.get("given_name_norm"), right.get("given_name_norm")
    family_l, family_r = left.get("family_name_norm"), right.get("family_name_norm")
    phone_l, phone_r = left.get("phone_norm"), right.get("phone_norm")
    phone_suffix_l, phone_suffix_r = left.get("phone_suffix"), right.get("phone_suffix")
    address_l, address_r = left.get("address_norm"), right.get("address_norm")
    member_l, member_r = left.get("member_suffix"), right.get("member_suffix")
    dob_l, dob_r = left.get("dob"), right.get("dob")
    by_l, by_r = left.get("birth_year"), right.get("birth_year")
    nicknames_l = NICKNAMES.get(given_l or "", set())
    nicknames_r = NICKNAMES.get(given_r or "", set())

    return {
        "given_similarity": _similarity(given_l, given_r),
        "family_similarity": _similarity(family_l, family_r),
        "full_name_similarity": _similarity(left.get("full_name_norm"), right.get("full_name_norm")),
        "given_exact": float(bool(given_l and given_l == given_r)),
        "family_exact": float(bool(family_l and family_l == family_r)),
        "family_phonetic": float(bool(left.get("family_key") and left.get("family_key") == right.get("family_key"))),
        "nickname_agreement": float(bool(given_r in nicknames_l or given_l in nicknames_r)),
        "dob_exact": float(bool(dob_l and dob_l == dob_r)),
        "birth_year_agree": float(bool(by_l and by_l == by_r)),
        "dob_year_only_left": float(dob_l is None and by_l is not None),
        "dob_year_only_right": float(dob_r is None and by_r is not None),
        "dob_day_month_swap": float(
            bool(dob_l and dob_r and dob_l.year == dob_r.year and dob_l.day == dob_r.month and dob_l.month == dob_r.day)
        ),
        "dob_distance_days": float(min(_date_distance(dob_l, dob_r), 3650)),
        "dob_missing_left": float(dob_l is None),
        "dob_missing_right": float(dob_r is None),
        "gender_agree": float(bool(left.get("gender") and left.get("gender") == right.get("gender"))),
        "gender_conflict": float(bool(left.get("gender") and right.get("gender") and left.get("gender") != right.get("gender"))),
        "phone_exact": float(bool(phone_l and phone_l == phone_r)),
        "phone_suffix_agree": float(bool(phone_suffix_l and phone_suffix_l == phone_suffix_r)),
        "phone_missing_left": float(not phone_l),
        "phone_missing_right": float(not phone_r),
        "address_similarity": _similarity(address_l, address_r),
        "member_suffix_agree": float(bool(member_l and member_l == member_r)),
        "member_suffix_conflict": float(bool(member_l and member_r and member_l != member_r)),
        "same_source": float(left.get("source_system") == right.get("source_system")),
    }


def feature_rows(records: list[dict[str, Any]], pairs: tuple[tuple[int, int], ...]) -> list[dict[str, float]]:
    return [pair_features(records[left], records[right]) for left, right in pairs]
