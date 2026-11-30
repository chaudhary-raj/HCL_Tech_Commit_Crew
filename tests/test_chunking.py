"""Tests for section-aware, table-preserving, and multi-page chunking."""

from __future__ import annotations

import unittest

from ingestion.chunker import AnnualReportChunker
from ingestion.document_metadata import ExtractedPage


class TestChunking(unittest.TestCase):
    def test_preserves_metadata_and_multipage_spans(self) -> None:
        pages = [
            ExtractedPage(
                doc_id="doc_tcs",
                company="TCS",
                report_title="Integrated Annual Report 2025-26",
                financial_year="FY2026",
                pdf_page=44,
                printed_page="42",
                section="Human Capital",
                text="Employee headcount stood at 607,979 professionals globally in FY2026.",
            ),
            ExtractedPage(
                doc_id="doc_tcs",
                company="TCS",
                report_title="Integrated Annual Report 2025-26",
                financial_year="FY2026",
                pdf_page=45,
                printed_page="43",
                section="Human Capital",
                text="Voluntary IT services attrition was reported at 13.3% on an LTM basis.",
            ),
        ]
        chunker = AnnualReportChunker(chunk_size=800, chunk_overlap=120)
        chunks = chunker.chunk_pages(pages)

        self.assertEqual(len(chunks), 1)
        ch = chunks[0]
        self.assertEqual(ch.company, "TCS")
        self.assertEqual(ch.financial_year, "FY2026")
        self.assertEqual(ch.pdf_pages, [44, 45])
        self.assertEqual(ch.printed_pages, ["42", "43"])
        self.assertEqual(ch.section, "Human Capital")

    def test_table_kept_intact_with_heading(self) -> None:
        page = ExtractedPage(
            doc_id="doc_infy",
            company="Infosys",
            report_title="Integrated Annual Report 2025-26",
            financial_year="FY2026",
            pdf_page=10,
            printed_page="12",
            section="Financial Performance",
            text=(
                "Key Financial Highlights\n\n"
                "[TABLE]\n"
                "| Metric | FY2026 |\n"
                "| --- | --- |\n"
                "| Operating Margin | 21.1% |\n"
                "[/TABLE]"
            ),
        )
        chunker = AnnualReportChunker(chunk_size=800, chunk_overlap=120)
        chunks = chunker.chunk_pages([page])

        self.assertEqual(len(chunks), 1)
        self.assertTrue(chunks[0].has_table)
        self.assertIn("Key Financial Highlights", chunks[0].chunk_text)
        self.assertIn("| Operating Margin | 21.1% |", chunks[0].chunk_text)

    def test_section_change_triggers_new_chunk(self) -> None:
        pages = [
            ExtractedPage(
                doc_id="doc_hcl",
                company="HCLTech",
                report_title="Integrated Annual Report 2025-26",
                financial_year="FY2026",
                pdf_page=20,
                printed_page="18",
                section="Business Strategy",
                text="HCLTech focuses on full-stack AI engineering and HCLSoftware.",
            ),
            ExtractedPage(
                doc_id="doc_hcl",
                company="HCLTech",
                report_title="Integrated Annual Report 2025-26",
                financial_year="FY2026",
                pdf_page=21,
                printed_page="19",
                section="Risk Management",
                text="Macroeconomic uncertainty and geopolitical volatility are key business risks.",
            ),
        ]
        chunker = AnnualReportChunker(chunk_size=800, chunk_overlap=120)
        chunks = chunker.chunk_pages(pages)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].section, "Business Strategy")
        self.assertEqual(chunks[1].section, "Risk Management")


if __name__ == "__main__":
    unittest.main()
