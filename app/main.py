"""HTTP entry point for the Patient Identity Workbench."""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.matching.inference import match_records
from app.matching.model import PairModel, load_pair_model

app = FastAPI(
    title="Patient Identity Workbench",
    description="Synthetic-data patient record matching and review service.",
    version="0.1.0",
)


class MatchRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(min_length=1)
    source_system: str = Field(min_length=1)
    source_record_id: str = Field(min_length=1)
    record_date: date
    first_name: str | None = None
    last_name: str | None = None
    date_of_birth: str | None = None
    gender: str | None = None
    phone: str | None = None
    address: str | None = None
    member_number_partial: str | None = None
    extra_field: str | None = None


class MatchRequest(BaseModel):
    records: list[MatchRecord] = Field(min_length=1, max_length=10_000)
    persist: bool = False

    @model_validator(mode="after")
    def unique_record_keys(self) -> "MatchRequest":
        record_ids = [record.record_id for record in self.records]
        source_keys = [(record.source_system, record.source_record_id) for record in self.records]
        if len(set(record_ids)) != len(record_ids):
            raise ValueError("record_id values must be unique within a batch")
        if len(set(source_keys)) != len(source_keys):
            raise ValueError("source_system/source_record_id pairs must be unique within a batch")
        return self


class LateBatchRequest(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1, max_length=10_000)


class ReviewDecisionRequest(BaseModel):
    action: Literal["accept", "reject"]
    actor: str = Field(default="reviewer", min_length=1, max_length=100)


@lru_cache(maxsize=1)
def _load_model() -> PairModel:
    model_path = Path(os.getenv("MODEL_PATH", "models/pair_model.joblib"))
    try:
        return load_pair_model(model_path)
    except (OSError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Matching model is unavailable") from exc


@app.get("/health", tags=["operations"])
def health() -> dict[str, str]:
    """Report process liveness. Database readiness is added with the data layer."""
    return {"status": "ok"}


@app.get("/ready", tags=["operations"])
def readiness() -> dict[str, str]:
    """Report readiness after PostgreSQL schema initialization."""
    import psycopg

    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise HTTPException(status_code=503, detail="DATABASE_URL is required")
    try:
        with psycopg.connect(dsn) as conn:
            ready = conn.execute(
                "SELECT to_regclass('public.source_record') IS NOT NULL"
            ).fetchone()[0]
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database is unavailable") from exc
    if not ready:
        raise HTTPException(status_code=503, detail="Database schema is not initialized")
    return {"status": "ready"}


@app.get("/version", tags=["operations"])
def version() -> dict[str, str]:
    """Return build and model metadata without exposing configuration secrets."""
    return {
        "commit_sha": os.getenv("GIT_SHA", "unknown"),
        "model_version": os.getenv("APP_MODEL_VERSION", "untrained"),
    }


@app.post("/match", tags=["matching"])
def match(request: MatchRequest) -> dict[str, Any]:
    """Match a submitted record batch using the shared local inference pipeline."""
    raw_records = [record.model_dump(mode="json") for record in request.records]
    model = _load_model()
    _, blocking, grouping = match_records(raw_records, model)
    persisted_assignments: dict[str, str] | None = None
    persistence: dict[str, Any] | None = None
    if request.persist:
        try:
            from db.persist_match import persist_match_result

            persistence = persist_match_result(
                raw_records,
                grouping.assignments,
                grouping.accepted_edges,
                grouping.review_cases,
                model.version,
            )
            persisted_assignments = persistence["assignments"]
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Match persistence failed") from exc
    visible_reviews = grouping.review_cases
    if persistence and persistence.get("already_persisted"):
        visible_reviews = []
    return {
        "model_version": model.version,
        "threshold": model.threshold,
        "record_count": len(raw_records),
        "candidate_pair_count": len(blocking.pairs),
        "blocking_by_rule": blocking.per_rule,
        "assignments": [
            {
                "record_id": record["record_id"],
                "entity_id": (
                    persisted_assignments[record["record_id"]]
                    if persisted_assignments is not None
                    else entity_id
                ),
            }
            for record, entity_id in zip(raw_records, grouping.assignments)
        ],
        "accepted_links": grouping.accepted_edges,
        "review_cases": visible_reviews,
        "persistence": persistence,
    }


@app.post("/batches/late", tags=["matching"])
def process_late_batch(request: LateBatchRequest) -> dict[str, Any]:
    """Incrementally link provisional source-E records against indexed history."""
    model = _load_model()
    try:
        from db.late_batch import process_source_e_late_batch

        return process_source_e_late_batch(request.records, model)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # Keep database driver details out of the public response.
        raise HTTPException(status_code=503, detail="Late-batch processing failed") from exc


@app.post("/records", tags=["records"])
def ingest_records(request: MatchRequest) -> dict[str, int]:
    """Persist source records and normalized fields idempotently."""
    from data.load import load_records

    raw_records = [record.model_dump(mode="json") for record in request.records]
    try:
        return {"processed_records": load_records(os.getenv("DATABASE_URL", ""), raw_records)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Record ingestion failed") from exc


@app.get("/reviews", tags=["review"])
def get_reviews(limit: int = Query(default=100, ge=1, le=1000)) -> dict[str, Any]:
    from db.reviews import list_pending_reviews

    try:
        return {"items": list_pending_reviews(limit)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Review queue is unavailable") from exc


@app.post("/reviews/{decision_id}/decision", tags=["review"])
def decide_review(decision_id: int, request: ReviewDecisionRequest) -> dict[str, Any]:
    from db.reviews import resolve_review

    try:
        return resolve_review(decision_id, request.action, request.actor)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Review decision failed") from exc


@app.get("/entities/{entity_id}", tags=["records"])
def get_entity(entity_id: int) -> dict[str, Any]:
    from db.queries import fetch_entity

    try:
        entity = fetch_entity(entity_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Entity lookup failed") from exc
    if entity is None:
        raise HTTPException(status_code=404, detail="Entity not found")
    return entity


@app.get("/export", tags=["records"])
def export_assignments() -> StreamingResponse:
    from db.queries import stream_active_assignments

    return StreamingResponse(
        stream_active_assignments(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=entity_assignments.csv"},
    )
