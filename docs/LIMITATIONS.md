# Known limitations

## Synthetic data scope
- Records are generated locally using Faker (`en_IN`) and rule-based corruptions (`data/generate.py`). They stress-test common surnames, shared households, twin lookalikes, correlated moves, and missing/year-only DOBs, but do not represent clinical population distributions or real patient demographics.
- Synthetic precision, recall, and F1 scores measure behavior on this benchmark only and must not be interpreted as clinical identity-matching accuracy.

## Matching and blocking boundaries
- **Blocking recall ceiling:** Multi-pass blocking achieves `0.8873` candidate recall on `dev`, meaning ~`11.3%` of true pairs (predominantly `sparse` records missing both full DOB and partial member numbers) are never generated as candidates. Because of this, the `sparse` cohort has `0.6453` pairwise recall (`0.7483` F1) on the frozen `test` split. Adding an extra fuzzy/trigram pass is future work and was omitted so SQL retrieval remains aligned with the 5 measured B-tree indexes.
- **Hard lookalike negatives:** Even with guarded clustering (`cluster.py`), `twin_lookalike` precision is `0.8172` (`123` impure clusters) on `test` when twins share surname, DOB, address, and household phone while missing distinguishing `member_number_partial` values.
- **Calibration:** Platt scaling improved ECE (`0.00462` → `0.00168`) on the internal calibration split but slightly increased Brier score (`0.00593` → `0.00618`), so raw classifier scores were kept under the selection policy.

## Source E and incremental path
- `app/sources/source_e.py` adapts the provisional source-E schema (`registry_id`, `patient_name`, `MM/DD/YYYY` birth date, `received_on`, `sex_code`, `mobile_number`, `residential_address`, `member_ref`, `program_id`). If an alternate external schema is supplied, update `adapt_source_e` and `tests/test_source_e.py`.
- `data/generate_late.py` produces a `6,000`-record provisional source-E batch (`5,000` known + `1,000` new entities); end-to-end persistence and indexed lookup are supported via `POST /batches/late`, while automated CI tests cover the core policy with mocked/in-memory fixtures (`tests/test_incremental.py`).

## Operational and security scope
- The FastAPI service and Streamlit workbench are local demonstration tools without authentication, RBAC, rate limiting, or production PHI encryption/audit controls.
- Batch HTTP matching (`POST /match` and `POST /batches/late`) is capped at `10,000` records per request; initial `140,000`-row history loading uses the CLI (`python -m db.bootstrap_history`).
