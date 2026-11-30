# Data Flow — Annual Report Intelligence RAG (R2)

## 1. Offline Ingestion & Indexing Flow

1. **Discovery & Deduplication (`ingestion/pdf_loader.py`)**:
   - Scans `data/reports/*.pdf` (optionally synced via `ingestion/drive_loader.py`).
   - Computes SHA-256 `file_hash`; skips unchanged documents already marked `PROCESSED` or `INDEXED` unless `--force` is passed.
2. **Extraction (`ingestion/text_extractor.py`)**:
   - Extracts per-page text with PyMuPDF (`fitz`, fallback `pypdf`) and tables with `pdfplumber` formatted as `[TABLE]...[/TABLE]` blocks.
   - Separately records `pdf_page` (1-indexed) and `printed_page` (header/footer page number), detects `section` heading, flags low-text pages (`< MIN_PAGE_CHARS`), and marks scanned PDFs as `OCR_REQUIRED` without silently skipping failed pages.
3. **Cleaning (`ingestion/text_cleaner.py`)**:
   - Applies Unicode NFKC normalization, repairs hyphenated line breaks, removes repeated running headers/footers across pages, and preserves all financial figures, currency symbols, percentages, headings, and tables.
4. **Chunking (`ingestion/chunker.py`)**:
   - Builds paragraph-, section-, and table-aware chunks (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`), attaches preceding headings to tables, and stores `pdf_pages` and `printed_pages` arrays for multi-page spans.
5. **Persistence & Vector Indexing (`storage/metadata_store.py`, `rag/vector_store.py`)**:
   - Saves document register, pages, and chunks to SQLite (`data/metadata.db`) plus JSON snapshots in `data/extracted/` and `data/processed/`.
   - Encodes unindexed chunks with `BAAI/bge-small-en-v1.5` (L2-normalized), inserts into FAISS `IndexFlatIP` (`indexes/faiss.index`), and persists `indexes/vector_id_map.json`.

## 2. Online Query & Validation Flow

1. `QueryAnalyzer` extracts target companies, financial year, section hint, query type (`comparison`, `numerical_fact`, `qualitative`, `unsupported_prediction`), and flags ambiguous company references.
2. `HybridRetriever` runs FAISS semantic search + BM25 keyword search (separately per company when multiple companies are targeted) and combines them via Reciprocal Rank Fusion (`RRF_K=60`), with optional Cross-Encoder reranking.
3. `EvidenceValidator` (Stages 1 & 2) filters chunks by metadata match, combined semantic/lexical relevance, and numeric-fact presence for numerical queries.
4. `CoverageValidator` (Stage 3) verifies per-company coverage and records missing companies.
5. `GeminiClient` generates structured JSON containing `status`, `answer`, `claims` (with `source_ids`), and `missing_information`.
6. `CitationValidator` (Stage 4) and `AnswerValidator` (Stage 5) verify every `source_id` against the retrieved pool and SQLite `MetadataStore`, check numeric grounding, optionally run secondary Gemini verification, retry once with a wider retrieval window on failure, or return `RefusalHandler.build_not_found()`.
