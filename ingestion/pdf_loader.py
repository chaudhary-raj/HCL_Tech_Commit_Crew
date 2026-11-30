"""Local PDF ingestion orchestrator with SHA-256 deduplication and source register tracking."""

from __future__ import annotations

import json
import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import Settings
from ingestion.chunker import AnnualReportChunker
from ingestion.document_metadata import (
    DocumentMetadata,
    compute_file_hash,
    infer_company_name,
    infer_financial_year,
    infer_report_title,
    load_metadata_overrides,
)
from ingestion.text_cleaner import clean_document_pages
from ingestion.text_extractor import PDFTextExtractor
from storage.metadata_store import MetadataStore

logger = logging.getLogger(__name__)


class PDFIngestionPipeline:
    """Ingests one or more PDF annual reports from a local directory into MetadataStore."""

    def __init__(self, settings: Settings, store: MetadataStore) -> None:
        self.settings = settings
        self.store = store
        self.extractor = PDFTextExtractor(
            min_page_chars=settings.min_page_chars,
            scanned_ratio_threshold=settings.scanned_page_ratio_threshold,
        )
        self.chunker = AnnualReportChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def ingest_file(
        self,
        pdf_path: Path,
        overrides: Optional[Dict[str, str]] = None,
        force: bool = False,
        source_type: str = "local",
        source_uri: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ingest a single PDF with duplicate detection and graceful error handling."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists() or not pdf_path.is_file():
            return {"file": str(pdf_path), "status": "ERROR", "reason": "File does not exist"}

        file_size = pdf_path.stat().st_size
        if file_size == 0:
            logger.error("Skipping empty PDF file: %s", pdf_path.name)
            return {"file": pdf_path.name, "status": "FAILED", "reason": "Empty PDF file (0 bytes)"}

        file_hash = compute_file_hash(pdf_path)
        doc_id = f"doc_{file_hash[:16]}"

        existing = self.store.get_document_by_hash(file_hash)
        if existing and not force and existing.get("status") in {"PROCESSED", "INDEXED"}:
            logger.info(
                "Skipping duplicate document %s (matches %s / %s)",
                pdf_path.name,
                existing["company"],
                existing["doc_id"],
            )
            return {
                "file": pdf_path.name,
                "doc_id": existing["doc_id"],
                "company": existing["company"],
                "financial_year": existing["financial_year"],
                "status": "SKIPPED_DUPLICATE",
            }

        # Inspect PDF header to validate integrity and infer metadata
        try:
            total_pages, sample_text, pdf_meta = self.extractor.inspect_pdf_header(pdf_path)
        except Exception as exc:
            logger.error("Invalid or corrupt PDF %s: %s", pdf_path.name, exc)
            failed_doc = DocumentMetadata(
                doc_id=doc_id,
                file_name=pdf_path.name,
                file_path=str(pdf_path.resolve()),
                file_hash=file_hash,
                file_size_bytes=file_size,
                company=(overrides or {}).get("company") or "Unknown",
                report_title=(overrides or {}).get("report_title") or pdf_path.stem,
                financial_year=(overrides or {}).get("financial_year") or "UNKNOWN_FY",
                status="FAILED",
                error_message=f"Invalid PDF: {exc}",
                source_type=source_type,
                source_uri=source_uri,
            )
            self.store.upsert_document(failed_doc.to_dict())
            return {
                "file": pdf_path.name,
                "doc_id": doc_id,
                "status": "FAILED",
                "reason": f"Invalid PDF: {exc}",
            }

        overrides = overrides or {}
        financial_year = overrides.get("financial_year") or infer_financial_year(sample_text, pdf_path.name)
        company = overrides.get("company") or infer_company_name(sample_text, pdf_path.name, pdf_meta)
        report_title = overrides.get("report_title") or infer_report_title(
            sample_text, pdf_path.name, financial_year
        )

        # Extract and clean pages
        raw_pages, summary = self.extractor.extract_pages(
            pdf_path=pdf_path,
            doc_id=doc_id,
            company=company,
            report_title=report_title,
            financial_year=financial_year,
        )
        cleaned_pages = clean_document_pages(raw_pages)
        chunks = self.chunker.chunk_pages(cleaned_pages)

        status = "OCR_REQUIRED" if summary["ocr_required"] else "PROCESSED"
        error_msg = (
            "PDF appears to be scanned with insufficient selectable text; OCR is required."
            if summary["ocr_required"]
            else None
        )

        doc_meta = DocumentMetadata(
            doc_id=doc_id,
            file_name=pdf_path.name,
            file_path=str(pdf_path.resolve()),
            file_hash=file_hash,
            file_size_bytes=file_size,
            company=company,
            report_title=report_title,
            financial_year=financial_year,
            total_pages=summary["total_pages"],
            machine_readable=summary["machine_readable"],
            ocr_required=summary["ocr_required"],
            low_text_pages=summary["low_text_pages"],
            failed_pages=summary["failed_pages"],
            status=status,
            error_message=error_msg,
            source_type=source_type,
            source_uri=source_uri,
        )

        # Persist to SQLite source register and JSON snapshots
        self.settings.ensure_directories()
        self.store.upsert_document(doc_meta.to_dict())
        self.store.save_pages(doc_id, [p.to_dict() for p in cleaned_pages])
        self.store.save_chunks(doc_id, [c.to_dict() for c in chunks])

        extracted_out = self.settings.extracted_directory / f"{doc_id}_pages.json"
        extracted_out.write_text(
            json.dumps([p.to_dict() for p in cleaned_pages], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        processed_out = self.settings.processed_directory / f"{doc_id}_chunks.json"
        processed_out.write_text(
            json.dumps([c.to_dict() for c in chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        logger.info(
            "Ingested %s | company=%s | FY=%s | pages=%d | chunks=%d | status=%s",
            pdf_path.name,
            company,
            financial_year,
            summary["total_pages"],
            len(chunks),
            status,
        )
        return {
            "file": pdf_path.name,
            "doc_id": doc_id,
            "company": company,
            "report_title": report_title,
            "financial_year": financial_year,
            "total_pages": summary["total_pages"],
            "chunks_created": len(chunks),
            "ocr_required": summary["ocr_required"],
            "status": status,
        }

    def ingest_directory(
        self, reports_dir: Optional[Path] = None, force: bool = False
    ) -> List[Dict[str, Any]]:
        """Discover and ingest all PDF files in the configured reports directory."""
        target_dir = Path(reports_dir or self.settings.data_directory)
        target_dir.mkdir(parents=True, exist_ok=True)
        overrides_map = load_metadata_overrides(target_dir)

        pdf_files = sorted(target_dir.glob("*.pdf"))
        if not pdf_files:
            logger.warning("No PDF files found in %s", target_dir.resolve())
            return []

        results: List[Dict[str, Any]] = []
        for pdf_file in pdf_files:
            file_override = overrides_map.get(pdf_file.name) or overrides_map.get(pdf_file.stem)
            res = self.ingest_file(pdf_file, overrides=file_override, force=force)
            results.append(res)
        return results

    def ingest_preprocessed_directory(self, processed_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
        """Load existing chunk snapshots directly, without opening or extracting PDFs."""
        source_dir = Path(processed_dir or self.settings.processed_directory)
        results: List[Dict[str, Any]] = []
        for chunk_file in sorted(source_dir.glob("*_chunks.json")):
            try:
                chunks = json.loads(chunk_file.read_text(encoding="utf-8"))
                if not isinstance(chunks, list) or not chunks:
                    raise ValueError("chunk file must contain a non-empty JSON array")
                doc_ids = {str(c["doc_id"]) for c in chunks}
                if len(doc_ids) != 1:
                    raise ValueError("all chunks must belong to one document")
                doc_id = doc_ids.pop()
                required = {"chunk_id", "company", "report_title", "financial_year", "pdf_page", "chunk_text"}
                if any(not isinstance(c, dict) or not required.issubset(c) for c in chunks):
                    raise ValueError(f"each chunk must contain {', '.join(sorted(required))}")
                digest = hashlib.sha256(chunk_file.read_bytes()).hexdigest()
                company = str(chunks[0]["company"])
                report_title = str(chunks[0]["report_title"])
                financial_year = str(chunks[0]["financial_year"])
                if any((c["company"], c["report_title"], c["financial_year"]) != (company, report_title, financial_year) for c in chunks):
                    raise ValueError("chunks contain inconsistent document metadata")
                max_page = max(int(p) for c in chunks for p in c.get("pdf_pages", [c["pdf_page"]]))
                doc = DocumentMetadata(
                    doc_id=doc_id, file_name=chunk_file.name, file_path=str(chunk_file.resolve()),
                    file_hash=digest, file_size_bytes=chunk_file.stat().st_size,
                    company=company, report_title=report_title, financial_year=financial_year,
                    total_pages=max_page, status="PROCESSED", source_type="preprocessed",
                )
                self.settings.ensure_directories()
                self.store.upsert_document(doc.to_dict())
                already_loaded = bool(self.store.list_chunks(doc_id=doc_id))
                if not already_loaded:
                    self.store.save_chunks(doc_id, chunks)
                page_file = self.settings.extracted_directory / f"{doc_id}_pages.json"
                if page_file.exists() and not self.store.get_pages(doc_id):
                    pages = json.loads(page_file.read_text(encoding="utf-8"))
                    if isinstance(pages, list):
                        self.store.save_pages(doc_id, pages)
                results.append({"file": chunk_file.name, "doc_id": doc_id, "company": company,
                                "financial_year": financial_year, "chunks_loaded": len(chunks),
                                "status": "ALREADY_LOADED" if already_loaded else "PREPROCESSED_LOADED"})
            except Exception as exc:
                logger.exception("Could not load preprocessed chunks from %s", chunk_file)
                results.append({"file": chunk_file.name, "status": "FAILED", "reason": str(exc)})
        if not results:
            logger.warning("No preprocessed *_chunks.json files found in %s", source_dir.resolve())
        return results
