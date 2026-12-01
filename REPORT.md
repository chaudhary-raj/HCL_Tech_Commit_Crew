# Hackathon Report — R2: Annual Report Intelligence RAG Pipeline

**Event:** HCLTech AI Hackathon — NIT Kurukshetra  
**Scope:** R2 (Evidence-Validated Annual Report Intelligence RAG)  
**Team Members:** `[TEAM TO FILL IN]`

---

## 1. Approach Summary

We built a modular, verifiable RAG pipeline designed for long-form NSE-listed IT company annual reports (Infosys, HCLTech, and TCS Integrated Annual Reports for FY2025-26). The system combines **hybrid retrieval (Qdrant + BM25 + Reciprocal Rank Fusion)** with **per-company retrieval isolation** and a **5-stage deterministic validation layer** powered by **OpenRouter** to verify metadata, numerical sufficiency, company coverage, citation integrity, and claim-level grounding before emitting an answer.

## 2. Tools, Models, and Key Libraries

- **LLM & SDK:** OpenRouter API (`llm/openrouter_client.py`) via the official OpenAI-compatible Python SDK (`openai`, `base_url=https://openrouter.ai/api/v1`, configurable `OPENROUTER_MODEL`, default `openai/gpt-4o-mini`, `TEMPERATURE=0`).
- **Embeddings:** Local Sentence Transformers (`BAAI/bge-small-en-v1.5`, L2-normalized) to eliminate embedding API cost.
- **Vector Database & Retrieval:** **Qdrant** (`qdrant-client`, supporting both Qdrant Cloud via `QDRANT_URL`/`QDRANT_API_KEY` and local persistent on-disk storage, with server-side payload filtering) + `rank-bm25` (`BM25Okapi`) fused via Reciprocal Rank Fusion (`RRF_K=60`), with optional Cross-Encoder reranking.
- **Document Parsing:** PyMuPDF (`fitz`) + `pdfplumber` for table-aware extraction (`pypdf` fallback).
- **Storage & Serving:** SQLite (`storage/metadata_store.py`), FastAPI + Uvicorn (`api/`), Streamlit (`app/`), Pydantic, `pytest`.

## 3. System Architecture

1. **Ingestion (`ingestion/`):** Multi-PDF local and optional Google Drive ingestion with SHA-256 deduplication, separate tracking of `pdf_page` vs. `printed_page`, running header/footer cleaning, and section/table-aware chunking (`800` tokens, `120` overlap).
2. **Storage (`storage/`, `rag/vector_store.py`):** Persistent SQLite source register + persistent Qdrant collection with payload indexes on `company_lower`, `financial_year_lower`, and `pdf_pages`.
3. **Hybrid Retrieval (`rag/`):** `QueryAnalyzer` routes company, financial year, numerical, comparison, and unsupported-prediction queries; `HybridRetriever` executes company-isolated Qdrant + BM25 + RRF fusion.
4. **Validation & Refusal (`validation/`, `rag/refusal_handler.py`):** 5-stage validation pipeline producing strictly `ANSWERED`, `PARTIALLY_ANSWERED`, or `NOT_FOUND`.
5. **Interfaces (`api/`, `app/`):** REST API (`/health`, `/documents`, `/ingest`, `/query`) and Streamlit Citation & Evidence Explorer.

## 4. Constraints

- **R2 Scope Only:** No financial comparison charts, automated revenue calculations, investment recommendations, share-price forecasts, or external web/news retrieval.
- **Exclusive Knowledge Source:** Answers must be grounded strictly in the ingested annual report PDFs.
- **Security:** No hardcoded `OPENROUTER_API_KEY`, `QDRANT_API_KEY`, or Google service-account credentials in code or Git history.
- **Sandbox Build Constraints:** Outbound internet access and third-party package installation (`openai`, `qdrant-client`, `PyMuPDF`, `sentence-transformers`, `streamlit`) were disabled in the build sandbox, and two PDFs exceeded the 10 MB Drive MCP download ceiling. Local execution with `.env` keys and all three PDFs is required to record live OpenRouter + Qdrant evaluation metrics.

## 5. Assumptions

- The three target PDFs in the shared Google Drive folder are machine-readable FY2025-26 (`FY2026`) Integrated Annual Reports (verified via Drive inspection and local extraction of Infosys's 383-page PDF).
- Users run the application with Python 3.11+ and valid `OPENROUTER_API_KEY` (and optional Qdrant Cloud `QDRANT_URL`/`QDRANT_API_KEY`) in `.env`.

## 6. Top Five Design Decisions

1. **Deterministic Python Citation Resolution:** OpenRouter never outputs page numbers directly; it cites `chunk_id`s that Python resolves and cross-checks against SQLite `MetadataStore`.
2. **Qdrant Server-Side Payload Filtering + Company Isolation:** Multi-company queries run separate Qdrant-filtered searches per company so peer metrics never leak across companies.
3. **Separate `pdf_page` and `printed_page` Lineage:** Real annual reports offset printed page numbers from PDF indices (e.g., Infosys PDF page 3 is printed page 5); storing both ensures exact verification.
4. **Numerical Evidence Sufficiency Gate:** Prevents the LLM from guessing metrics when retrieved passages contain only qualitative statements.
5. **Local BGE Embeddings + OpenRouter + Qdrant Cloud/Local Flexibility:** Keeps embedding cost at zero, leverages OpenRouter's generous free-tier tokens, and works seamlessly with either Qdrant Cloud or zero-config local disk storage.

## 7. AI Coding Assistant Usage

An AI coding assistant architected and implemented the repository, migrated the LLM/vector layers to OpenRouter and Qdrant, inspected the shared Drive folder, and ran offline automated verification. `[TEAM TO FILL IN: Document local edits, prompt tuning, or live debugging performed by the team.]`

## 8. Prior Work or Libraries Referred To

- OpenRouter API (`https://openrouter.ai/api/v1`) via `openai` Python SDK
- Qdrant Vector Search Engine (`qdrant-client`)
- Sentence Transformers (`BAAI/bge-small-en-v1.5`)
- `rank-bm25`, FastAPI, Pydantic, Streamlit, PyMuPDF, `pdfplumber`

## 9. Failed Attempts & Live Evaluation Results

- **Drive MCP 10 MB Download Limit:** Direct sandbox download of `hcl annual report.pdf` (15.91 MB) and `tcs annual report.pdf` (22.12 MB) hit the 10 MB MCP ceiling; handled via local `data/reports/` ingestion and `ingestion/drive_loader.py`.
- **Live 3-PDF OpenRouter + Qdrant Evaluation Metrics:** `[TEAM TO FILL IN after running python scripts/ingest_documents.py and python evaluation/evaluate.py with all 3 PDFs and .env keys]`:
  - Retrieval Recall@K: `[TBD]`
  - Citation Correctness: `[TBD]`
  - Answer Correctness: `[TBD]`
  - Evidence Coverage: `[TBD]`
  - Unsupported-Answer Rate: `[TBD]`
  - Correct Refusal Rate: `[TBD]`
  - Average Response Latency (ms): `[TBD]`
