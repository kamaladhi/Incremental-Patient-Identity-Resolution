"""Streamlit review workbench for the FastAPI matching service."""
from __future__ import annotations

import csv
import io
import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Patient Identity Workbench", layout="wide")
st.title("Patient Identity Workbench")
st.caption("Synthetic-data identity matching, review, and incremental late-batch linking.")

api_url = st.sidebar.text_input(
    "API base URL", os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
).rstrip("/")


def api_call(path: str, method: str = "GET", payload: Any | None = None) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        f"{api_url}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            raw = response.read()
            return json.loads(raw) if raw else {}
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach API: {exc.reason}") from exc


def csv_records(uploaded_file) -> list[dict[str, str]]:
    text = uploaded_file.getvalue().decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


tab_match, tab_late, tab_reviews = st.tabs(["Match records", "Late batch", "Review queue"])

with tab_match:
    st.subheader("Match and persist a source-record batch")
    uploaded = st.file_uploader("Upload canonical CSV", type=["csv"], key="match_csv")
    if uploaded and st.button("Run matching", key="run_match"):
        try:
            records = csv_records(uploaded)
            if records and "registry_id" in records[0] and "source_system" not in records[0]:
                st.warning("This file uses the source-E schema (`registry_id`). Switch to the **Late batch** tab to process it.")
            else:
                with st.spinner("Matching and persisting batch..."):
                    result = api_call(
                        "/match", method="POST", payload={"records": records, "persist": True}
                    )
                st.session_state["last_match_result"] = result
        except Exception as exc:
            st.error(str(exc))

    result = st.session_state.get("last_match_result")
    if result:
        cols = st.columns(4)
        cols[0].metric("Records", result["record_count"])
        cols[1].metric("Candidate pairs", result["candidate_pair_count"])
        cols[2].metric("Entity groups", len({row["entity_id"] for row in result["assignments"]}))
        cols[3].metric("Review cases", len(result["review_cases"]))
        persistence = result.get("persistence") or {}
        st.caption(
            f"Model {result['model_version']} | auto-link threshold "
            f"{result['threshold']:.3f} | persisted: {persistence.get('persisted', False)}"
        )
        st.dataframe(pd.DataFrame(result["assignments"]), use_container_width=True)
        if result["review_cases"]:
            st.subheader("Uncertain pairs")
            st.dataframe(pd.DataFrame(result["review_cases"]), use_container_width=True)
        csv_buffer = io.StringIO()
        writer = csv.DictWriter(csv_buffer, fieldnames=("record_id", "entity_id"))
        writer.writeheader()
        writer.writerows(result["assignments"])
        st.download_button(
            "Download assignments CSV",
            data=csv_buffer.getvalue(),
            file_name="entity_assignments.csv",
            mime="text/csv",
        )

with tab_late:
    st.subheader("Link a source-E late batch")
    st.info("This adapter format is provisional. Replace it with the exact kickoff source format.")
    late_upload = st.file_uploader("Upload source-E CSV", type=["csv"], key="late_csv")
    if late_upload and st.button("Process late batch", key="run_late"):
        try:
            with st.spinner("Linking source-E records against indexed history..."):
                result = api_call(
                    "/batches/late",
                    method="POST",
                    payload={"records": csv_records(late_upload)},
                )
            st.session_state["last_late_result"] = result
        except Exception as exc:
            st.error(str(exc))
    late_result = st.session_state.get("last_late_result")
    if late_result:
        st.metric("Records processed", late_result["records"])
        st.metric("Candidates considered", late_result["candidate_count"])
        st.dataframe(pd.DataFrame(late_result["assignments"]), use_container_width=True)
        if late_result["review_cases"]:
            st.subheader("Late-batch review cases")
            st.dataframe(pd.DataFrame(late_result["review_cases"]), use_container_width=True)

with tab_reviews:
    st.subheader("Persisted review queue")
    if st.button("Refresh queue"):
        try:
            st.session_state["review_queue"] = api_call("/reviews")["items"]
        except Exception as exc:
            st.error(str(exc))
    for item in st.session_state.get("review_queue", []):
        with st.container(border=True):
            st.write(
                f"Decision {item['decision_id']} | score {item['proposed_score']} | "
                f"reasons: {', '.join(item['reason_codes'])}"
            )
            with st.expander("Compare source records"):
                left_record, right_record = st.columns(2)
                left_record.json(item.get("record_a") or {})
                right_record.json(item.get("record_b") or {})
            left, right = st.columns(2)
            if left.button("Confirm link", key=f"accept_{item['decision_id']}"):
                try:
                    api_call(
                        f"/reviews/{item['decision_id']}/decision",
                        method="POST",
                        payload={"action": "accept", "actor": "workbench"},
                    )
                    st.success("Link confirmed.")
                    st.session_state["review_queue"] = [
                        queued for queued in st.session_state["review_queue"]
                        if queued["decision_id"] != item["decision_id"]
                    ]
                except Exception as exc:
                    st.error(str(exc))
            if right.button("Reject link", key=f"reject_{item['decision_id']}"):
                try:
                    api_call(
                        f"/reviews/{item['decision_id']}/decision",
                        method="POST",
                        payload={"action": "reject", "actor": "workbench"},
                    )
                    st.success("Link rejected.")
                    st.session_state["review_queue"] = [
                        queued for queued in st.session_state["review_queue"]
                        if queued["decision_id"] != item["decision_id"]
                    ]
                except Exception as exc:
                    st.error(str(exc))
