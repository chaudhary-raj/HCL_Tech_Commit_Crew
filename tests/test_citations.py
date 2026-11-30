"""Tests for deterministic citation validation and rejection of invented references."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag.vector_retriever import RetrievedChunk
from storage.metadata_store import MetadataStore
from validation.citation_validator import CitationValidator


class TestCitations(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MetadataStore(Path(self.tmp.name) / "metadata.db")
        self.store.upsert_document(
            {
                "doc_id": "doc_infy",
                "file_name": "infosys.pdf",
                "file_path": "/tmp/infosys.pdf",
                "file_hash": "h_infy",
                "company": "Infosys",
                "report_title": "Integrated Annual Report 2025-26",
                "financial_year": "FY2026",
                "total_pages": 383,
                "status": "INDEXED",
            }
        )
        self.store.save_chunks(
            "doc_infy",
            [
                {
                    "chunk_id": "chunk_valid_1",
                    "company": "Infosys",
                    "report_title": "Integrated Annual Report 2025-26",
                    "financial_year": "FY2026",
                    "pdf_page": 2,
                    "pdf_pages": [2],
                    "printed_page": "3",
                    "printed_pages": ["3"],
                    "section": "Corporate Overview",
                    "chunk_index": 0,
                    "token_count": 40,
                    "chunk_text": "Infosys Topaz powers the Infosys AI First Value Framework.",
                }
            ],
        )
        self.validator = CitationValidator(metadata_store=self.store)
        self.chunk = RetrievedChunk(
            chunk_id="chunk_valid_1",
            doc_id="doc_infy",
            company="Infosys",
            report_title="Integrated Annual Report 2025-26",
            financial_year="FY2026",
            pdf_page=2,
            pdf_pages=[2],
            printed_page="3",
            section="Corporate Overview",
            chunk_text="Infosys Topaz powers the Infosys AI First Value Framework.",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_valid_source_id_resolves_authoritative_citation(self) -> None:
        claims = [{"text": "Infosys Topaz powers the AI First Value Framework.", "source_ids": ["chunk_valid_1"]}]
        res = self.validator.validate_and_resolve(claims, [self.chunk])
        self.assertTrue(res.is_valid)
        self.assertEqual(len(res.citations), 1)
        self.assertEqual(res.citations[0]["pdf_page"], 2)
        self.assertEqual(res.citations[0]["printed_page"], "3")

    def test_invented_chunk_id_rejected(self) -> None:
        claims = [{"text": "Fabricated claim.", "source_ids": ["chunk_hallucinated_999"]}]
        res = self.validator.validate_and_resolve(claims, [self.chunk])
        self.assertFalse(res.is_valid)
        self.assertIn("chunk_hallucinated_999", res.invalid_source_ids)

    def test_tampered_page_number_rejected_against_metadata_store(self) -> None:
        tampered = RetrievedChunk(
            chunk_id="chunk_valid_1",
            doc_id="doc_infy",
            company="Infosys",
            report_title="Integrated Annual Report 2025-26",
            financial_year="FY2026",
            pdf_page=999,  # Tampered page number != 2 in MetadataStore
            printed_page="999",
            section="Corporate Overview",
            chunk_text="Infosys Topaz powers the Infosys AI First Value Framework.",
        )
        claims = [{"text": "Claim", "source_ids": ["chunk_valid_1"]}]
        res = self.validator.validate_and_resolve(claims, [tampered])
        self.assertFalse(res.is_valid)


if __name__ == "__main__":
    unittest.main()
