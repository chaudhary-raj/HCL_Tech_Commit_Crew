"""Pydantic schemas for the FastAPI backend (compatible with Pydantic v1 and v2)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

try:
    from pydantic import field_validator as _field_validator

    _PYDANTIC_V2 = True
except ImportError:
    from pydantic import validator as _validator  # type: ignore

    _PYDANTIC_V2 = False


class HealthResponse(BaseModel):
    status: str
    indexed_documents: int
    total_documents: int
    total_chunks: int
    index_ready: bool
    vector_backend: str
    openrouter_configured: bool
    openrouter_model: str
    available_companies: List[str]
    available_financial_years: List[str]


class DocumentItem(BaseModel):
    doc_id: str
    file_name: str
    company: str
    report_title: str
    financial_year: str
    total_pages: int
    machine_readable: bool
    ocr_required: bool
    low_text_pages: int
    failed_pages: int
    status: str
    error_message: Optional[str] = None


class DocumentsResponse(BaseModel):
    total: int
    companies: List[str]
    financial_years: List[str]
    documents: List[DocumentItem]


class IngestRequest(BaseModel):
    from_drive: bool = Field(default=False, description="Attempt to download PDFs from Google Drive first.")
    force: bool = Field(default=False, description="Re-process documents even if file hash already exists.")
    rebuild_index: bool = Field(default=False, description="Rebuild the entire Qdrant collection from scratch.")


class IngestResponse(BaseModel):
    status: str
    drive_sync: Optional[Dict[str, Any]] = None
    ingested_files: List[Dict[str, Any]]
    indexing: Dict[str, Any]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000, description="Natural-language question about the annual reports.")
    companies: Optional[List[str]] = Field(default=None, description="Optional company filter(s).")
    financial_year: Optional[str] = Field(default=None, description="Optional financial year filter (e.g. FY2026).")
    include_debug: bool = Field(default=True, description="Include retrieval transparency metadata.")

    if _PYDANTIC_V2:

        @_field_validator("question")
        @classmethod
        def validate_question(cls, v: str) -> str:
            cleaned = v.strip()
            if len(cleaned) < 3:
                raise ValueError("Question must be at least 3 characters long.")
            return cleaned

    else:

        @_validator("question")
        def validate_question(cls, v: str) -> str:
            cleaned = v.strip()
            if len(cleaned) < 3:
                raise ValueError("Question must be at least 3 characters long.")
            return cleaned


class CitationItem(BaseModel):
    company: str
    report_title: str
    financial_year: str
    pdf_page: int
    pdf_pages: List[int] = Field(default_factory=list)
    printed_page: Optional[str] = None
    section: Optional[str] = None
    chunk_id: str
    doc_id: Optional[str] = None
    file_path: Optional[str] = None
    supporting_text: Optional[str] = None


class ClaimItem(BaseModel):
    text: str
    source_ids: List[str]


class QueryResponse(BaseModel):
    status: str  # ANSWERED | PARTIALLY_ANSWERED | NOT_FOUND
    answer: str
    claims: List[ClaimItem] = Field(default_factory=list)
    citations: List[CitationItem] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    retrieval_debug: Optional[List[Dict[str, Any]]] = None
    validation_summary: Optional[Dict[str, Any]] = None
    latency_ms: Optional[float] = None
