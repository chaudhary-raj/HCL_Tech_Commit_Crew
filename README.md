<<<<<<< HEAD
# Annual Report Intelligence RAG Pipeline (R2 — OpenRouter + Qdrant)

An evidence-validated, hybrid Retrieval-Augmented Generation (RAG) system built for the **HCLTech AI Hackathon at NIT Kurukshetra** to analyze the Integrated Annual Reports of NSE-listed Indian IT companies using **OpenRouter** and **Qdrant** with deterministic page-level citations and strict hallucination refusal.

---

## 1. Project Overview

Annual Report Intelligence RAG (R2) ingests multi-hundred-page PDF annual reports, preserves exact PDF and printed page lineage through cleaning and section-aware chunking, retrieves evidence via **Qdrant semantic search + BM25 keyword search + Reciprocal Rank Fusion (RRF)**, and validates every factual claim and citation before returning an answer from **OpenRouter**.

## 2. Problem Statement

General-purpose LLM wrappers frequently hallucinate financial metrics, mix up figures across peer companies or financial years, and fabricate page citations when queried over long corporate filings. Analysts and hackathon judges need a system where **every statement is traceable to a verified page in the original annual report**—and where unsupported questions are explicitly refused.

## 3. Project Objectives

- Ingest multiple PDF annual reports dynamically without hardcoding company names.
- Preserve both **PDF page index** and **printed page number** across extraction, cleaning, chunking, and citations.
- Combine semantic search (**Qdrant** + `BAAI/bge-small-en-v1.5`) and exact keyword search (**BM25**) via Reciprocal Rank Fusion (RRF) with strict per-company isolation.
- Enforce a 5-stage evidence, coverage, citation, and claim-level validation layer powered by **OpenRouter** (`llm/openrouter_client.py`).
- Refuse unsupported, predictive, or out-of-scope questions with an explicit `NOT_FOUND` response.
- Expose a clean FastAPI backend and Streamlit Citation & Evidence Explorer UI.

**Scope Limitation (R2 Only):** This repository intentionally excludes financial comparison charts, automated revenue calculations, share price predictions, investment recommendations, and external web/news retrieval.

## 4. System Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/DATA_FLOW.md](docs/DATA_FLOW.md), and [docs/VALIDATION_STRATEGY.md](docs/VALIDATION_STRATEGY.md) for detailed diagrams and flow descriptions.

```
Google Drive / data/reports/*.pdf
  -> PyMuPDF + pdfplumber Extraction -> Text Cleaning -> Section/Table-Aware Chunking
  -> SQLite Source Register (data/metadata.db) + Qdrant Collection (Cloud or Local Disk)
  -> QueryAnalyzer -> HybridRetriever (Qdrant + BM25 + RRF, per-company isolated)
  -> 5-Stage Validation (Evidence -> Coverage -> OpenRouter JSON -> Citation -> Claim)
  -> FastAPI (/health, /documents, /ingest, /query) -> Streamlit Evidence Explorer
```

## 5. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| LLM & SDK | **OpenRouter API** via official OpenAI-compatible SDK (`openai`, `base_url=https://openrouter.ai/api/v1`) |
| PDF & Table Extraction | PyMuPDF (`fitz`), `pdfplumber`, `pypdf` |
| Embeddings | Sentence Transformers (`BAAI/bge-small-en-v1.5`, local) |
| Vector Database | **Qdrant** (`qdrant-client`, Cloud via `QDRANT_URL` + `QDRANT_API_KEY`, or local on-disk) |
| Keyword Retrieval | BM25 (`rank-bm25`) |
| Fusion & Reranking | Reciprocal Rank Fusion (RRF) + optional Cross-Encoder |
| Backend / Frontend | FastAPI + Uvicorn / Streamlit |
| Metadata Storage | SQLite (`storage/database.py`, `storage/metadata_store.py`) |
| Validation & Config | Pydantic, `python-dotenv`, Python `logging` |
| Testing | `pytest` |

## 6. Google Drive Folder Integration & Inspection Results

Shared folder inspected: [ANUUAL REPORTS TCS , INFOSYS,HCLTECH](https://drive.google.com/drive/folders/1quMsgBI1zDUqiHrcNpZCFkjOQi8tDYau?usp=drive_link)

| File Name | Drive File ID | Size | Company | Report Title | Financial Year | PDF Page Count | Extractability |
|---|---|---|---|---|---|---|---|
| `infosys annual report.pdf` | `1GlEyrsXGmXWeJILHv3Ly-EyXHyGziIA_` | 8.93 MB | Infosys | Integrated Annual Report 2025-26 | FY2026 | **383** (verified locally) | Machine-readable |
| `hcl annual report.pdf` | `1icMmuW4CqJJtIO4-0FXeMH6-iGfjspgJ` | 15.91 MB | HCLTech | Integrated Annual Report 2025-26 | FY2026 | Pending local download* | Machine-readable |
| `tcs annual report.pdf` | `1rcbVJhztdmsyzPdief_PtCM4_77DU_4G` | 22.12 MB | TCS | Integrated Annual Report 2025-26 | FY2026 | Pending local download* | Machine-readable |

*\*Note on Drive access:* Authenticated Drive listing verified all three files are machine-readable FY2026 Integrated Annual Reports; `infosys annual report.pdf` (8.93 MB) was downloaded and inspected locally (383 pages). `hcl annual report.pdf` and `tcs annual report.pdf` exceeded the 10 MB sandbox download ceiling.

## 7. Local PDF Ingestion Instructions

1. Download the three PDFs from the [Google Drive folder](https://drive.google.com/drive/folders/1quMsgBI1zDUqiHrcNpZCFkjOQi8tDYau?usp=drive_link) into `data/reports/`.
2. (Optional) Override inferred metadata via `data/reports/metadata_overrides.json`.

## 8. Python Environment Setup

### Windows PowerShell
```powershell
cd annual-report-rag
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Linux / macOS
```bash
cd annual-report-rag
python3.11 -m venv .venv
source .venv/bin/activate
```

## 9. API Key & Qdrant Configuration

Create `.env` from `.env.example` and add your OpenRouter and Qdrant credentials:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=openai/gpt-4o-mini

# Qdrant Cloud (or leave QDRANT_URL blank for local persistent Qdrant under indexes/qdrant)
QDRANT_URL=https://your-cluster-id.cloud.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_api_key_here
QDRANT_COLLECTION_NAME=annual_reports_r2
```

### Windows PowerShell
```powershell
Copy-Item .env.example .env
```

### Linux / macOS
```bash
cp .env.example .env
```

## 10. Dependency Installation

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 11. Document Ingestion Commands

```bash
# Ingest all PDFs in data/reports/ and incrementally upsert vectors into Qdrant
python scripts/ingest_documents.py

# Attempt Google Drive sync first, then ingest and upsert
python scripts/ingest_documents.py --from-drive

# Force re-extraction of existing PDFs
python scripts/ingest_documents.py --force

# Fast path: load existing processed chunk JSON files without opening PDFs
python scripts/ingest_documents.py --preprocessed
```

`--preprocessed` imports `data/processed/*_chunks.json` directly into SQLite. It skips PDF inspection, text/table extraction, cleaning, and chunking. If the vector index is missing or stale, the command indexes the imported chunks; embedding/index creation still takes time on the first run. To use a different snapshot directory, pass `--preprocessed-dir path/to/chunks`. Then run evaluation with `python evaluation/evaluate.py`.

## 12. Index Generation Commands

```bash
# Delete and cleanly rebuild the Qdrant collection from SQLite chunks
python scripts/rebuild_index.py
```

## 13. FastAPI Execution

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
Open interactive Swagger docs at `http://127.0.0.1:8000/docs`.

## 14. Streamlit Execution

```bash
streamlit run app/streamlit_app.py
```

## 15. API Endpoint Documentation

See [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) for full schemas covering `GET /health`, `GET /documents`, `POST /ingest`, and `POST /query`.

## 16. Example Questions

**Answerable:**
1. *"What AI-related initiatives does Infosys discuss in its Integrated Annual Report 2025-26?"*
2. *"What was the employee headcount of TCS in FY2026?"*
3. *"What are the major business risks disclosed by HCLTech in FY2026?"*
4. *"Compare the AI initiatives of TCS, Infosys, and HCLTech in FY2026."*

**Unanswerable (Refused with `NOT_FOUND`):**
1. *"What will be the revenue of TCS in FY2030?"*
2. *"Which company will have the highest market capitalization in 2030?"*

## 17. Citation Methodology

- `pdf_page` and `printed_page` are stored independently; multi-page chunks store `pdf_pages` and `printed_pages` arrays.
- OpenRouter outputs `source_ids` (`chunk_id`), which `validation/citation_validator.py` resolves and validates deterministically against the retrieved chunk pool and SQLite `MetadataStore`.

## 18. Evidence Validation Methodology

1. **Retrieval Relevance**: Metadata match + RRF score + combined semantic/lexical overlap.
2. **Evidence Sufficiency**: Rejects qualitative-only passages when a numerical fact is requested.
3. **Company Coverage**: Tracks per-company support; discloses missing companies (`PARTIALLY_ANSWERED`).
4. **Citation Validation**: Rejects any invented or unretrieved `chunk_id`.
5. **Claim-Level Support**: Verifies every claim has valid `source_ids`, checks numeric grounding against cited chunks, and optionally runs a secondary OpenRouter claim verifier.

## 19. Refusal Methodology

When evidence is missing, unverified, or predictive, `rag/refusal_handler.py` returns `status: "NOT_FOUND"` with:

> NOT FOUND IN THE PROVIDED ANNUAL REPORTS.
> The requested information could not be verified from the available report evidence. The system will not generate an unsupported answer.

## 20. Testing Instructions

```bash
pytest -v
python evaluation/evaluate.py
```

## 21. Known Limitations

- Scanned image-only PDFs are detected and flagged `OCR_REQUIRED`; an external OCR pass is required before chunking them.
- Cross-encoder reranking and secondary OpenRouter claim verification are disabled by default to keep demo latency low; enable via `.env`.

## 22. Troubleshooting

- **`Qdrant vector index is not ready` (HTTP 503):** Place PDFs in `data/reports/` and run `python scripts/ingest_documents.py`.
- **`OPENROUTER_API_KEY is not configured` (HTTP 503):** Verify `.env` exists in the project root with a valid `OPENROUTER_API_KEY`.
- **Qdrant Cloud authentication error:** Confirm both `QDRANT_URL` (including `:6333`) and `QDRANT_API_KEY` are set correctly in `.env`, or leave `QDRANT_URL` empty to use local on-disk Qdrant.

## 23. Future Improvements

- Integrated OCR fallback for scanned annexures.
- Qdrant native sparse + dense hybrid vector indexing alongside SQLite BM25.
- Multi-year trend tracking across FY2024–FY2026 filings.
=======
# HCL_Tech_Commit_Crew
My squad name is Commit Crew
>>>>>>> aaedf87e7fc2d7a925fe2747f319c6e8710e6b8f
