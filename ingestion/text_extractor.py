"""Page-wise PDF text and table extraction using PyMuPDF (primary) and pdfplumber."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ingestion.document_metadata import (
    ExtractedPage,
    detect_printed_page_number,
    detect_section_heading,
)

logger = logging.getLogger(__name__)


def _format_table_as_markdown(table: List[List[Optional[str]]]) -> str:
    """Convert a pdfplumber table grid into a clean pipe-delimited block."""
    cleaned_rows: List[List[str]] = []
    for row in table:
        if not row:
            continue
        cells = [" ".join((c or "").split()) for c in row]
        if any(cells):
            cleaned_rows.append(cells)
    if len(cleaned_rows) < 2:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    lines = ["[TABLE]"]
    lines.append("| " + " | ".join(padded[0]) + " |")
    lines.append("| " + " | ".join(["---"] * col_count) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("[/TABLE]")
    return "\n".join(lines)


class PDFTextExtractor:
    """Extracts structured page-level text and tables from PDF annual reports.

    Uses PyMuPDF (fitz) for fast layout-preserving text extraction and pdfplumber
    for table-aware extraction. Falls back to pypdf if PyMuPDF is unavailable.
    """

    def __init__(
        self,
        min_page_chars: int = 50,
        scanned_ratio_threshold: float = 0.50,
        extract_tables: bool = True,
    ) -> None:
        self.min_page_chars = min_page_chars
        self.scanned_ratio_threshold = scanned_ratio_threshold
        self.extract_tables = extract_tables

    def inspect_pdf_header(self, pdf_path: Path, sample_pages: int = 5) -> Tuple[int, str, Dict[str, Any]]:
        """Read page count, opening text sample, and raw PDF metadata."""
        try:
            import fitz  # type: ignore

            with fitz.open(str(pdf_path)) as doc:
                total_pages = len(doc)
                meta = dict(doc.metadata or {})
                snippets = []
                for idx in range(min(sample_pages, total_pages)):
                    snippets.append(doc[idx].get_text("text") or "")
                return total_pages, "\n".join(snippets), meta
        except ImportError:
            from pypdf import PdfReader

            reader = PdfReader(str(pdf_path))
            total_pages = len(reader.pages)
            raw_meta = reader.metadata or {}
            meta = {k.lstrip("/").lower(): str(v) for k, v in raw_meta.items() if v}
            snippets = []
            for idx in range(min(sample_pages, total_pages)):
                snippets.append(reader.pages[idx].extract_text() or "")
            return total_pages, "\n".join(snippets), meta

    def extract_pages(
        self,
        pdf_path: Path,
        doc_id: str,
        company: str,
        report_title: str,
        financial_year: str,
    ) -> Tuple[List[ExtractedPage], Dict[str, Any]]:
        """Extract all pages from a PDF without silently skipping failed pages."""
        pages: List[ExtractedPage] = []
        low_text_pages = 0
        failed_pages = 0
        previous_section = "Corporate Overview"

        use_fitz = False
        try:
            import fitz  # type: ignore

            use_fitz = True
        except ImportError:
            fitz = None  # type: ignore

        pdfplumber_doc = None
        if self.extract_tables:
            try:
                import pdfplumber

                pdfplumber_doc = pdfplumber.open(str(pdf_path))
            except Exception as exc:
                logger.warning("pdfplumber unavailable for %s: %s", pdf_path.name, exc)

        try:
            if use_fitz:
                doc = fitz.open(str(pdf_path))
                total_pages = len(doc)
            else:
                from pypdf import PdfReader

                doc = PdfReader(str(pdf_path))
                total_pages = len(doc.pages)

            for idx in range(total_pages):
                pdf_page_num = idx + 1
                try:
                    if use_fitz:
                        raw_text = doc[idx].get_text("text") or ""
                    else:
                        raw_text = doc.pages[idx].extract_text() or ""

                    table_blocks: List[str] = []
                    if pdfplumber_doc is not None and idx < len(pdfplumber_doc.pages):
                        try:
                            tables = pdfplumber_doc.pages[idx].extract_tables() or []
                            for tbl in tables:
                                md_table = _format_table_as_markdown(tbl)
                                if md_table:
                                    table_blocks.append(md_table)
                        except Exception as tbl_exc:
                            logger.debug(
                                "Table extraction skipped on %s p.%d: %s",
                                pdf_path.name,
                                pdf_page_num,
                                tbl_exc,
                            )

                    combined_text = raw_text.strip()
                    if table_blocks:
                        combined_text = (
                            f"{combined_text}\n\n" + "\n\n".join(table_blocks)
                            if combined_text
                            else "\n\n".join(table_blocks)
                        )

                    char_count = len(combined_text)
                    status = "OK"
                    if char_count < self.min_page_chars:
                        low_text_pages += 1
                        status = "LOW_TEXT"

                    printed_page = detect_printed_page_number(raw_text, pdf_page_num)
                    section = detect_section_heading(raw_text, previous_section)
                    previous_section = section

                    pages.append(
                        ExtractedPage(
                            doc_id=doc_id,
                            company=company,
                            report_title=report_title,
                            financial_year=financial_year,
                            pdf_page=pdf_page_num,
                            printed_page=printed_page,
                            section=section,
                            text=combined_text,
                            char_count=char_count,
                            has_tables=bool(table_blocks),
                            extraction_status=status,
                        )
                    )
                except Exception as page_exc:
                    failed_pages += 1
                    logger.error(
                        "Failed to extract %s PDF page %d: %s",
                        pdf_path.name,
                        pdf_page_num,
                        page_exc,
                    )
                    pages.append(
                        ExtractedPage(
                            doc_id=doc_id,
                            company=company,
                            report_title=report_title,
                            financial_year=financial_year,
                            pdf_page=pdf_page_num,
                            printed_page=None,
                            section=previous_section,
                            text="",
                            char_count=0,
                            has_tables=False,
                            extraction_status="FAILED",
                            error_message=str(page_exc),
                        )
                    )

            if use_fitz:
                doc.close()
        finally:
            if pdfplumber_doc is not None:
                pdfplumber_doc.close()

        low_ratio = (low_text_pages / total_pages) if total_pages > 0 else 1.0
        ocr_required = total_pages == 0 or low_ratio >= self.scanned_ratio_threshold
        summary = {
            "total_pages": total_pages,
            "low_text_pages": low_text_pages,
            "failed_pages": failed_pages,
            "machine_readable": not ocr_required,
            "ocr_required": ocr_required,
        }
        if ocr_required:
            logger.warning(
                "Document %s appears to be scanned (%.1f%% low-text pages). OCR is required.",
                pdf_path.name,
                low_ratio * 100,
            )
        return pages, summary
