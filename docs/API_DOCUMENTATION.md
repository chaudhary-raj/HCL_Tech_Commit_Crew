# API Documentation — Annual Report Intelligence RAG (R2)

Base URL (local default): `http://127.0.0.1:8000`
Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

## `GET /health`
Returns application health, indexing readiness, and available metadata.

**Response `200 OK`:**
```json
{
  "status": "ok",
  "indexed_documents": 3,
  "total_documents": 3,
  "total_chunks": 1420,
  "index_ready": true,
  "gemini_configured": true,
  "available_companies": ["HCLTech", "Infosys", "TCS"],
  "available_financial_years": ["FY2026"]
}
```

## `GET /documents`
Returns the SQLite source register for all ingested annual reports.

**Response `200 OK`:**
```json
{
  "total": 3,
  "companies": ["HCLTech", "Infosys", "TCS"],
  "financial_years": ["FY2026"],
  "documents": [
    {
      "doc_id": "doc_...",
      "file_name": "infosys annual report.pdf",
      "company": "Infosys",
      "report_title": "Integrated Annual Report 2025-26",
      "financial_year": "FY2026",
      "total_pages": 383,
      "machine_readable": true,
      "ocr_required": false,
      "low_text_pages": 1,
      "failed_pages": 0,
      "status": "INDEXED",
      "error_message": null
    }
  ]
}
```

## `POST /ingest`
Triggers PDF ingestion from `data/reports/` (optionally syncing from Google Drive) and updates the FAISS index.

**Request Body:**
```json
{
  "from_drive": false,
  "force": false,
  "rebuild_index": false
}
```

## `POST /query`
Executes hybrid retrieval, 5-stage evidence validation, and citation-verified answer generation.

**Request Body:**
```json
{
  "question": "What AI-related initiatives does Infosys discuss in its annual report?",
  "companies": ["Infosys"],
  "financial_year": "FY2026",
  "include_debug": true
}
```

**Response `200 OK`:**
```json
{
  "status": "ANSWERED",
  "answer": "Infosys discusses its Infosys AI First Value Framework powered by Infosys Topaz™ and Infosys Topaz Fabric™...",
  "claims": [
    {
      "text": "Infosys discusses Infosys Topaz™ and Infosys Topaz Fabric™ under its AI First Value Framework.",
      "source_ids": ["chunk_..."]
    }
  ],
  "citations": [
    {
      "company": "Infosys",
      "report_title": "Integrated Annual Report 2025-26",
      "financial_year": "FY2026",
      "pdf_page": 2,
      "pdf_pages": [2],
      "printed_page": "3",
      "section": "Corporate Overview",
      "chunk_id": "chunk_...",
      "doc_id": "doc_...",
      "supporting_text": "..."
    }
  ],
  "missing_information": []
}
```

**Error Codes:**
- `422 Unprocessable Entity`: Invalid or too-short question payload.
- `503 Service Unavailable`: Missing FAISS vector index or missing/failing `GEMINI_API_KEY`.
- `500 Internal Server Error`: Unexpected internal processing error (secrets redacted).
