# System Architecture — Annual Report Intelligence RAG (R2)

## High-Level Component Diagram

```
[Google Drive / Local data/reports/*.pdf]
                 |
                 v
+--------------------------------------+
| 1. Ingestion & Metadata Layer        |
|  - drive_loader.py / pdf_loader.py   |
|  - text_extractor.py (PyMuPDF +      |
|    pdfplumber table extraction)      |
|  - text_cleaner.py (NFKC, headers)   |
|  - chunker.py (section/table-aware)  |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| 2. Persistent Storage Layer          |
|  - SQLite Source Register & Chunks   |
|    (storage/metadata_store.py)       |
|  - Qdrant Vector Collection          |
|    (Cloud or local persistent disk)  |
|    (rag/vector_store.py)             |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| 3. Query & Hybrid Retrieval Layer    |
|  - query_analyzer.py (company, FY,   |
|    numerical, prediction routing)    |
|  - vector_retriever.py (Qdrant)      |
|  - keyword_retriever.py (BM25)       |
|  - hybrid_retriever.py (RRF +        |
|    per-company isolation)            |
|  - reranker.py (optional CrossEnc)   |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| 4. 5-Stage Evidence Validation Layer |
|  - evidence_validator.py (Stages 1-2)|
|  - coverage_validator.py (Stage 3)   |
|  - llm/openrouter_client.py (OpenRouter      |
|    structured JSON generation)       |
|  - citation_validator.py (Stage 4)   |
|  - answer_validator.py (Stage 5)     |
|  - refusal_handler.py (NOT_FOUND)    |
+------------------+-------------------+
                   |
                   v
+--------------------------------------+
| 5. Presentation Layer                |
|  - FastAPI REST API (api/)           |
|  - Streamlit Explorer UI (app/)      |
+--------------------------------------+
```
