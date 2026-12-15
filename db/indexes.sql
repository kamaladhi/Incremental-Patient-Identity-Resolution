-- Candidate-retrieval indexes. Run only after loading representative history.
-- Capture EXPLAIN (ANALYZE, BUFFERS) for the matching SELECT before and after these.
CREATE INDEX IF NOT EXISTS ix_norm_phone_birth_year
    ON normalized_record(phone_suffix, birth_year) WHERE phone_suffix IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_norm_family_birth_year
    ON normalized_record(family_key, birth_year) WHERE family_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_norm_dob_given_key
    ON normalized_record(dob, given_key) WHERE dob IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_norm_member_family
    ON normalized_record(member_suffix, family_key)
    WHERE member_suffix IS NOT NULL AND family_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_norm_given_initial_family_birth_year
    ON normalized_record((left(given_name_norm, 1)), family_key, birth_year)
    WHERE given_name_norm IS NOT NULL AND family_key IS NOT NULL AND birth_year IS NOT NULL;
