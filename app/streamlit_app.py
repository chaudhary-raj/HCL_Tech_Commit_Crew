"""Streamlit frontend for Annual Report Intelligence RAG Pipeline (R2 — OpenRouter + Qdrant)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Annual Report Intelligence RAG (R2)",
    page_icon="📄",
    layout="wide",
)


def fetch_health() -> Dict[str, Any]:
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(f"{API_BASE_URL}/health")
        resp.raise_for_status()
        return resp.json()


def fetch_documents() -> Dict[str, Any]:
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(f"{API_BASE_URL}/documents")
        resp.raise_for_status()
        return resp.json()


def query_backend(
    question: str,
    companies: List[str],
    financial_year: str | None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "question": question,
        "companies": companies or None,
        "financial_year": financial_year or None,
        "include_debug": True,
    }
    with httpx.Client(timeout=90.0) as client:
        resp = client.post(f"{API_BASE_URL}/query", json=payload)
        if resp.status_code >= 400:
            detail = resp.json().get("detail", resp.text)
            raise RuntimeError(f"API error ({resp.status_code}): {detail}")
        return resp.json()


def main() -> None:
    st.title("Annual Report Intelligence RAG (R2)")
    st.caption(
        "Evidence-validated Q&A over NSE-listed Indian IT Annual Reports — "
        "Hybrid Qdrant + BM25 + RRF Retrieval powered by OpenRouter with Page-Level Citations."
    )

    try:
        health = fetch_health()
        docs_payload = fetch_documents()
    except Exception as exc:
        st.error(
            f"Cannot reach FastAPI backend at `{API_BASE_URL}`. "
            f"Start the API server first (`uvicorn api.main:app --reload`). Details: {exc}"
        )
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Indexed Reports", health.get("indexed_documents", 0))
    col2.metric("Indexed Chunks", health.get("total_chunks", 0))
    col3.metric(
        f"Vector DB ({health.get('vector_backend', 'qdrant')})",
        "READY" if health.get("index_ready") else "NOT INDEXED",
    )
    col4.metric(
        f"OpenRouter ({health.get('openrouter_model', 'openai/gpt-4o-mini')})",
        "CONFIGURED" if health.get("openrouter_configured") else "MISSING KEY",
    )

    companies = health.get("available_companies") or []
    years = health.get("available_financial_years") or []

    with st.expander("Source Register & Indexed Reports", expanded=False):
        if docs_payload.get("documents"):
            st.dataframe(docs_payload["documents"], use_container_width=True)
        else:
            st.info("No reports ingested yet. Place PDFs in `data/reports/` and run ingestion.")

    st.divider()

    st.subheader("Ask Annual Report AI")
    f_col1, f_col2 = st.columns([2, 1])
    selected_companies = f_col1.multiselect(
        "Filter by Company (optional)",
        options=companies,
        default=[],
        help="Leave blank to auto-detect companies from your question.",
    )
    selected_fy = f_col2.selectbox(
        "Filter by Financial Year (optional)",
        options=["All"] + years,
        index=0,
    )

    question = st.text_area(
        "Enter your question",
        placeholder="e.g., What AI-related initiatives does Infosys discuss in its annual report?",
        height=90,
    )

    ask_clicked = st.button("Ask Annual Report AI", type="primary")

    if ask_clicked:
        if not question.strip():
            st.warning("Please enter a question.")
            return
        with st.spinner("Running Qdrant + BM25 hybrid retrieval, evidence validation, and citation checks..."):
            try:
                result = query_backend(
                    question=question.strip(),
                    companies=selected_companies,
                    financial_year=None if selected_fy == "All" else selected_fy,
                )
            except Exception as exc:
                st.error(str(exc))
                return

        status_val = result.get("status", "NOT_FOUND")
        latency_ms = result.get("latency_ms")

        if status_val == "NOT_FOUND":
            st.error("Status: NOT FOUND")
            st.markdown(f"> {result.get('answer', '').replace(chr(10), '  ' + chr(10) + '> ')}")
            missing = result.get("missing_information") or []
            if missing:
                st.markdown("**Missing / Unverified Information:**")
                for item in missing:
                    st.markdown(f"- {item}")
        elif status_val == "PARTIALLY_ANSWERED":
            st.warning("Status: PARTIALLY ANSWERED")
            st.markdown(result.get("answer", ""))
            missing = result.get("missing_information") or []
            if missing:
                st.info("**Missing Information Disclosed:**\n" + "\n".join(f"- {m}" for m in missing))
        else:
            st.success("Status: ANSWERED")
            st.markdown(result.get("answer", ""))

        if latency_ms is not None:
            st.caption(f"End-to-end latency: {latency_ms:.1f} ms")

        citations = result.get("citations") or []
        if citations:
            st.subheader("Citation & Evidence Explorer")
            for idx, cit in enumerate(citations, start=1):
                printed_label = cit.get("printed_page") or "N/A"
                header = (
                    f"[{idx}] {cit['company']} — {cit['report_title']} ({cit['financial_year']}) | "
                    f"PDF Page {cit['pdf_page']} (Printed Page: {printed_label})"
                )
                with st.expander(header, expanded=(idx == 1)):
                    st.markdown(
                        f"**Section:** {cit.get('section', 'General')}  \n"
                        f"**Source Chunk ID:** `{cit['chunk_id']}`"
                    )
                    file_path = cit.get("file_path")
                    if file_path and Path(file_path).exists():
                        pdf_uri = Path(file_path).resolve().as_uri() + f"#page={cit['pdf_page']}"
                        st.markdown(f"[Open Local PDF at Page {cit['pdf_page']}]({pdf_uri})")
                    st.text_area(
                        "Exact Supporting Evidence",
                        value=cit.get("supporting_text", ""),
                        height=160,
                        disabled=True,
                        key=f"cit_text_{idx}_{cit['chunk_id']}",
                    )

        with st.expander("Retrieval Transparency & Evidence Validation", expanded=False):
            val_summary = result.get("validation_summary") or {}
            st.markdown("**Validation Result:**")
            st.json(val_summary)

            debug_chunks = result.get("retrieval_debug") or []
            if debug_chunks:
                st.markdown("**Retrieved Chunks (Qdrant + BM25 + RRF):**")
                st.dataframe(debug_chunks, use_container_width=True)
            else:
                st.info("No chunks were retrieved for this query.")


if __name__ == "__main__":
    main()
