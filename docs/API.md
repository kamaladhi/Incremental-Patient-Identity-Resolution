# API and workbench guide

Run the API with `python -m uvicorn app.main:app --reload`; the interactive OpenAPI page is `/docs`. Set `DATABASE_URL` for database-backed routes and `MODEL_PATH` if the model artifact is outside `models/pair_model.joblib`.

## Routes

| Method and path | Behavior |
|---|---|
| `GET /health` | Returns process liveness without checking dependencies. |
| `GET /ready` | Returns ready only when PostgreSQL can be reached and `source_record` exists. |
| `GET /version` | Returns configured commit and model version labels. |
| `POST /records` | Idempotently ingests canonical source records and their normalized fields. It does not assign entities. |
| `POST /match` | Matches a canonical batch in memory. `persist` defaults to `false`; set it to `true` to persist entity assignments and audit/review events. |
| `POST /batches/late` | Adapts provisional source-E records, queries indexed history, and transactionally persists incremental outcomes. |
| `GET /reviews?limit=100` | Lists pending decisions with evidence from both source rows. `limit` is 1-1000. |
| `POST /reviews/{decision_id}/decision` | Accepts or rejects a pending pair. Accepting merges the higher entity ID into the lower ID, preserves prior active-link rows as inactive history, and records the decision. |
| `GET /entities/{entity_id}` | Returns the entity and active source records. |
| `GET /export` | Streams active record/entity links as CSV. |

## Canonical record shape

`POST /records` and `/match` accept `records`, a list of up to 10,000 records. Every record requires `record_id`, `source_system`, `source_record_id`, and ISO `record_date`. The remaining canonical fields are `first_name`, `last_name`, `date_of_birth`, `gender`, `phone`, `address`, `member_number_partial`, and `extra_field`; they may be null or omitted. Unknown keys are rejected. `record_id` and `(source_system, source_record_id)` must be unique within a request.

## Match request

```json
{
  "persist": true,
  "records": [
    {
      "record_id": "clinic_a_0001",
      "source_system": "clinic_a",
      "source_record_id": "A-0001",
      "record_date": "2026-01-05",
      "first_name": "Ananya",
      "last_name": "Kumar",
      "date_of_birth": "1990-01-02",
      "gender": "F",
      "phone": "9876543210",
      "address": "1 Main Street",
      "member_number_partial": "1234"
    }
  ]
}
```

`persist: true` requires an initialized database. Repeating an all-linked batch returns the existing entity IDs. A batch mixing linked and unlinked records returns HTTP 409 rather than silently changing existing entity assignments; use `/batches/late` for incremental records. Invalid schemas return 422, unavailable database/model dependencies return 503, and missing entity/review IDs return 404.

## Source-E late batch

The current placeholder adapter expects `registry_id`, `patient_name`, `birth_date` in `MM/DD/YYYY`, `received_on`, `sex_code`, `mobile_number`, `residential_address`, `member_ref`, and `program_id`. This is only an internal development convention. Change the adapter and tests to the exact kickoff source format and required extra field before presenting compatibility as complete.

Repeated source-E registry IDs that already have active assignments return those assignments and do not create duplicate links. The response includes input count, already-processed count, candidate count, assignments/statuses, and review pairs.

## Streamlit workbench

Start it with `streamlit run ui/workbench.py`. The UI can:

- Upload canonical records, request matching with persistence, and download current assignments.
- Upload the provisional source-E late format and view candidate and assignment outcomes.
- Load pending reviews, inspect both raw source payloads, and accept or reject a pair.

For local use it defaults to `http://127.0.0.1:8000`. Set `API_BASE_URL` when the API runs elsewhere. In Compose, the UI calls `http://api:8000` over the internal service network.
