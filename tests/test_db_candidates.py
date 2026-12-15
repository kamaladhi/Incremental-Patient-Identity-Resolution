from datetime import date

from db.candidates import candidate_predicate


def test_database_candidate_blocks_use_same_given_initial_as_batch_matcher() -> None:
    clauses, params = candidate_predicate(
        {
            "given_name_norm": "ananya",
            "given_key": "ana",
            "family_key": "K560",
            "birth_year": 1990,
            "dob": date(1990, 1, 2),
        }
    )

    assert clauses == [
        "(n.family_key = %s AND n.birth_year = %s)",
        "(n.dob = %s AND n.given_key = %s)",
        "(left(n.given_name_norm, 1) = %s AND n.family_key = %s AND n.birth_year = %s)",
    ]
    assert params == ["K560", 1990, date(1990, 1, 2), "ana", "a", "K560", 1990]
