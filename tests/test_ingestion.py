"""Tests for PDF ingestion, duplicate detection, malformed PDF handling, and text cleaning."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from config import Settings
from ingestion.document_metadata import (
    ExtractedPage,
    detect_printed_page_number,
    infer_company_name,
    infer_financial_year,
)
from ingestion.pdf_loader import PDFIngestionPipeline
from ingestion.text_cleaner import clean_document_pages
from storage.metadata_store import MetadataStore


class TestIngestion(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.settings = Settings(
            data_directory=root / "reports",
            extracted_directory=root / "extracted",
            processed_directory=root / "processed",
            index_directory=root / "indexes",
            database_path=root / "metadata.db",
        )
        self.settings.ensure_directories()
        self.store = MetadataStore(self.settings.database_path)
        self.pipeline = PDFIngestionPipeline(self.settings, self.store)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_empty_and_malformed_pdfs_handled_gracefully(self) -> None:
        empty_pdf = self.settings.data_directory / "empty.pdf"
        empty_pdf.write_bytes(b"")
        res_empty = self.pipeline.ingest_file(empty_pdf)
        self.assertEqual(res_empty["status"], "FAILED")

        corrupt_pdf = self.settings.data_directory / "corrupt.pdf"
        corrupt_pdf.write_bytes(b"NOT A VALID PDF FILE CONTENT")
        res_corrupt = self.pipeline.ingest_file(corrupt_pdf)
        self.assertEqual(res_corrupt["status"], "FAILED")
        docs = self.store.list_documents()
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["status"], "FAILED")

    def test_duplicate_document_detection_via_hash(self) -> None:
        from pypdf import PdfWriter

        pdf_path = self.settings.data_directory / "sample_report.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with pdf_path.open("wb") as fh:
            writer.write(fh)

        first = self.pipeline.ingest_file(pdf_path)
        self.assertIn(first["status"], {"PROCESSED", "OCR_REQUIRED"})
        # Mark as processed to simulate non-scanned duplicate check
        self.store.update_document_status(first["doc_id"], "PROCESSED")

        second = self.pipeline.ingest_file(pdf_path)
        self.assertEqual(second["status"], "SKIPPED_DUPLICATE")

    def test_metadata_inference_and_printed_page_detection(self) -> None:
        sample = "Infosys Integrated Annual Report 2025-26\nNavigate your next"
        self.assertEqual(infer_financial_year(sample, "infosys.pdf"), "FY2026")
        self.assertEqual(infer_company_name(sample, "infosys.pdf"), "Infosys")
        self.assertEqual(
            detect_printed_page_number("Infosys Integrated Annual Report 2025-26\n5\nBody text", 3),
            "5",
        )

    def test_text_cleaner_preserves_financial_figures_and_removes_headers(self) -> None:
        pages = [
            ExtractedPage(
                doc_id="d1",
                company="HCLTech",
                report_title="Integrated Annual Report 2025-26",
                financial_year="FY2026",
                pdf_page=i,
                printed_page=str(i),
                section="Financial Performance",
                text=(
                    "HCLTech Integrated Annual Report\n"
                    f"Advanced AI revenue reached $620 million and dividend payout was 97.6% on page {i}.\n"
                    "Page 12 of 400"
                ),
            )
            for i in range(1, 7)
        ]
        cleaned = clean_document_pages(pages)
        self.assertNotIn("HCLTech Integrated Annual Report", cleaned[0].text)
        self.assertNotIn("Page 12 of 400", cleaned[0].text)
        self.assertIn("$620 million", cleaned[0].text)
        self.assertIn("97.6%", cleaned[0].text)


if __name__ == "__main__":
    unittest.main()
