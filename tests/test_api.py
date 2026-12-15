from fastapi.testclient import TestClient
import numpy as np

import app.main as api_module
from app.main import app


client = TestClient(app)


def test_health_endpoint_reports_process_liveness() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_version_endpoint_reports_build_metadata(monkeypatch) -> None:
    monkeypatch.setenv("GIT_SHA", "test-sha")
    monkeypatch.setenv("APP_MODEL_VERSION", "test-model")

    response = client.get("/version")

    assert response.status_code == 200
    assert response.json() == {
        "commit_sha": "test-sha",
        "model_version": "test-model",
    }


def test_match_endpoint_uses_the_shared_inference_pipeline(monkeypatch) -> None:
    class StubModel:
        version = "test-model"
        threshold = 0.5

        def predict_proba(self, rows):
            return np.full(len(rows), 0.9)

    monkeypatch.setattr(api_module, "_load_model", lambda: StubModel())
    records = [
        {
            "record_id": "r1",
            "source_system": "clinic_a",
            "source_record_id": "a1",
            "record_date": "2025-01-01",
            "first_name": "Ananya",
            "last_name": "Kumar",
            "date_of_birth": "1990-01-02",
            "gender": "F",
            "phone": "9876543210",
            "address": "1 Main Street",
            "member_number_partial": "1234",
        },
        {
            "record_id": "r2",
            "source_system": "lab_b",
            "source_record_id": "b1",
            "record_date": "2025-01-02",
            "first_name": "Ananya",
            "last_name": "Kumar",
            "date_of_birth": "02/01/1990",
            "gender": "F",
            "phone": "9876543210",
            "address": "1 Main Street",
            "member_number_partial": "1234",
        },
    ]

    response = client.post("/match", json={"records": records})

    assert response.status_code == 200
    payload = response.json()
    assert payload["candidate_pair_count"] == 1
    assert payload["assignments"][0]["entity_id"] == payload["assignments"][1]["entity_id"]


def test_match_endpoint_can_persist_stable_entity_ids(monkeypatch) -> None:
    import db.persist_match as persistence

    class StubModel:
        version = "test-model"
        threshold = 0.5

        def predict_proba(self, rows):
            return np.full(len(rows), 0.9)

    monkeypatch.setattr(api_module, "_load_model", lambda: StubModel())
    monkeypatch.setattr(
        persistence,
        "persist_match_result",
        lambda records, assignments, accepted, reviews, version: {
            "persisted": True,
            "already_persisted": False,
            "assignments": {record["record_id"]: "entity-42" for record in records},
            "entity_count": 1,
            "review_count": len(reviews),
        },
    )
    record = {
        "record_id": "r1",
        "source_system": "clinic_a",
        "source_record_id": "a1",
        "record_date": "2025-01-01",
        "first_name": "Ananya",
        "last_name": "Kumar",
        "date_of_birth": "1990-01-02",
    }

    response = client.post("/match", json={"records": [record], "persist": True})

    assert response.status_code == 200
    payload = response.json()
    assert payload["persistence"]["persisted"] is True
    assert payload["assignments"] == [{"record_id": "r1", "entity_id": "entity-42"}]


def test_match_rejects_duplicate_record_ids() -> None:
    record = {
        "record_id": "r1",
        "source_system": "clinic_a",
        "source_record_id": "a1",
        "record_date": "2025-01-01",
    }

    response = client.post("/match", json={"records": [record, record]})

    assert response.status_code == 422


def test_late_batch_endpoint_delegates_to_transactional_service(monkeypatch) -> None:
    import db.late_batch as late_batch_module

    class StubModel:
        version = "test-model"
        threshold = 0.5

    monkeypatch.setattr(api_module, "_load_model", lambda: StubModel())
    monkeypatch.setattr(
        late_batch_module,
        "process_source_e_late_batch",
        lambda records, model: {"records": len(records), "candidate_count": 3},
    )

    response = client.post(
        "/batches/late",
        json={"records": [{"registry_id": "R-1", "patient_name": "A B"}]},
    )

    assert response.status_code == 200
    assert response.json() == {"records": 1, "candidate_count": 3}


def test_ingest_endpoint_uses_loader(monkeypatch) -> None:
    import data.load as loader

    monkeypatch.setattr(loader, "load_records", lambda dsn, records: len(records))
    record = {
        "record_id": "r1",
        "source_system": "clinic_a",
        "source_record_id": "a1",
        "record_date": "2025-01-01",
        "first_name": "A",
        "last_name": "B",
    }

    response = client.post("/records", json={"records": [record]})

    assert response.status_code == 200
    assert response.json() == {"processed_records": 1}


def test_review_routes_delegate_and_return_resolution(monkeypatch) -> None:
    import db.reviews as review_repository

    monkeypatch.setattr(review_repository, "list_pending_reviews", lambda limit: [{"decision_id": 4}])
    monkeypatch.setattr(
        review_repository,
        "resolve_review",
        lambda decision_id, action, actor: {"decision_id": decision_id, "status": "accepted"},
    )

    queue = client.get("/reviews")
    decision = client.post("/reviews/4/decision", json={"action": "accept"})

    assert queue.status_code == 200
    assert queue.json() == {"items": [{"decision_id": 4}]}
    assert decision.status_code == 200
    assert decision.json() == {"decision_id": 4, "status": "accepted"}
