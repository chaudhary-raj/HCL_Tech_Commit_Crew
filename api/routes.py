"""FastAPI route definitions for health, documents, ingestion, and RAG querying."""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request, status

from api.schemas import (
    DocumentItem,
    DocumentsResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from ingestion.drive_loader import DriveLoader
from ingestion.pdf_loader import PDFIngestionPipeline
from llm.openrouter_client import OpenRouterClientError

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_runtime(request: Request) -> Any:
    return request.app.state.runtime


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    rt = _get_runtime(request)
    docs = rt.metadata_store.list_documents()
    indexed_docs = sum(1 for d in docs if d.get("status") == "INDEXED")
    return HealthResponse(
        status="ok",
        indexed_documents=indexed_docs,
        total_documents=len(docs),
        total_chunks=rt.metadata_store.count_chunks(),
        index_ready=rt.vector_store.is_ready,
        vector_backend=rt.vector_store.backend_name,
        openrouter_configured=bool(rt.settings.openrouter_api_key),
        openrouter_model=rt.settings.openrouter_model,
        available_companies=rt.metadata_store.get_available_companies(),
        available_financial_years=rt.metadata_store.get_available_financial_years(),
    )


@router.get("/documents", response_model=DocumentsResponse, tags=["Documents"])
def list_documents(request: Request) -> DocumentsResponse:
    rt = _get_runtime(request)
    docs = rt.metadata_store.list_documents()
    items = [
        DocumentItem(
            doc_id=d["doc_id"],
            file_name=d["file_name"],
            company=d["company"],
            report_title=d["report_title"],
            financial_year=d["financial_year"],
            total_pages=d["total_pages"],
            machine_readable=d["machine_readable"],
            ocr_required=d["ocr_required"],
            low_text_pages=d["low_text_pages"],
            failed_pages=d["failed_pages"],
            status=d["status"],
            error_message=d.get("error_message"),
        )
        for d in docs
    ]
    return DocumentsResponse(
        total=len(items),
        companies=rt.metadata_store.get_available_companies(),
        financial_years=rt.metadata_store.get_available_financial_years(),
        documents=items,
    )


@router.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
def ingest_documents(payload: IngestRequest, request: Request) -> IngestResponse:
    rt = _get_runtime(request)
    drive_sync: Optional[dict] = None

    if payload.from_drive:
        loader = DriveLoader(
            folder_id=rt.settings.google_drive_folder_id,
            target_dir=rt.settings.data_directory,
            service_account_file=rt.settings.google_service_account_file,
        )
        drive_sync = loader.download_pdfs(overwrite=payload.force)

    pipeline = PDFIngestionPipeline(settings=rt.settings, store=rt.metadata_store)
    ingested_files = pipeline.ingest_directory(force=payload.force)

    try:
        if payload.rebuild_index:
            indexing = rt.vector_store.rebuild()
        else:
            indexing = rt.vector_store.index_chunks_incremental()
    except Exception as exc:
        logger.error("Qdrant indexing failed during /ingest: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document ingestion succeeded, but Qdrant indexing failed: {exc}",
        ) from exc

    return IngestResponse(
        status="completed",
        drive_sync=drive_sync,
        ingested_files=ingested_files,
        indexing=indexing,
    )


@router.post("/query", response_model=QueryResponse, tags=["RAG"])
def query_reports(payload: QueryRequest, request: Request) -> QueryResponse:
    rt = _get_runtime(request)

    if rt.metadata_store.count_chunks() == 0 or not rt.vector_store.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Qdrant vector index is not ready. Place annual report PDFs in data/reports/ and run ingestion first.",
        )

    try:
        result = rt.answer_generator.answer_question(
            question=payload.question,
            companies=payload.companies,
            financial_year=payload.financial_year,
        )
    except OpenRouterClientError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unhandled error during /query")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal query processing error: {type(exc).__name__}",
        ) from exc

    if not payload.include_debug:
        result["retrieval_debug"] = None

    return QueryResponse(**result)
