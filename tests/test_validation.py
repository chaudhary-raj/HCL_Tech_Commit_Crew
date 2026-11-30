"""Tests for evidence validation, numeric sufficiency, coverage, and claim grounding."""

from __future__ import annotations

import unittest

from rag.query_analyzer import QueryAnalysis
from rag.vector_retriever import RetrievedChunk
from validation.answer_validator import AnswerValidator
from validation.citation_validator import CitationValidator
from validation.coverage_validator import CoverageValidator
from validation.evidence_validator import EvidenceValidator


class TestValidation(unittest.TestCase):
    def test_wrong_company_attribution_rejected(self) -> None:
        ev = EvidenceValidator()
        analysis = QueryAnalysis(
            original_question="What is the attrition rate of Infosys?",
            companies=["Infosys"],
            is_numerical=True,
        )
        wrong_chunk = RetrievedChunk(
            chunk_id="c_tcs",
            doc_id="d_tcs",
            company="TCS",
            report_title="Annual Report 2025-26",
            financial_year="FY2026",
            pdf_page=10,
            chunk_text="TCS attrition rate was 13.3%.",
            vector_score=0.9,
            bm25_score=5.0,
            rrf_score=0.03,
        )
        res = ev.validate(analysis, [wrong_chunk], expected_company="Infosys")
        self.assertFalse(res.is_sufficient)

    def test_qualitative_passage_rejected_for_numerical_question(self) -> None:
        ev = EvidenceValidator()
        analysis = QueryAnalysis(
            original_question="What was the attrition rate of Infosys in FY2026?",
            companies=["Infosys"],
            financial_year="FY2026",
            is_numerical=True,
        )
        vague_chunk = RetrievedChunk(
            chunk_id="c_vague",
            doc_id="d_infy",
            company="Infosys",
            report_title="Integrated Annual Report 2025-26",
            financial_year="FY2026",
            pdf_page=40,
            chunk_text="Infosys continued to focus on employee retention and attrition management during FY2026.",
            vector_score=0.85,
            bm25_score=4.2,
            rrf_score=0.032,
        )
        res = ev.validate(analysis, [vague_chunk], expected_company="Infosys")
        self.assertFalse(res.is_sufficient)

    def test_partial_company_coverage_sets_partially_answered(self) -> None:
        cov_validator = CoverageValidator()
        c_tcs = RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            company="TCS",
            report_title="AR",
            financial_year="FY2026",
            pdf_page=5,
            chunk_text="TCS launched Full Stack AI Services.",
        )
        c_infy = RetrievedChunk(
            chunk_id="c2",
            doc_id="d2",
            company="Infosys",
            report_title="AR",
            financial_year="FY2026",
            pdf_page=2,
            chunk_text="Infosys launched Infosys Topaz.",
        )
        cov = cov_validator.validate(
            requested_companies=["TCS", "Infosys", "HCLTech"],
            validated_by_company={"TCS": [c_tcs], "Infosys": [c_infy], "HCLTech": []},
        )
        self.assertFalse(cov.is_complete)
        self.assertTrue(cov.has_any_coverage)
        self.assertEqual(cov.missing_companies, ["HCLTech"])

        ans_val = AnswerValidator(citation_validator=CitationValidator(metadata_store=None))
        verdict = ans_val.validate(
            question="Compare AI strategies of TCS, Infosys, and HCLTech.",
            llm_payload={
                "status": "PARTIALLY_ANSWERED",
                "answer": "TCS offers Full Stack AI Services and Infosys offers Infosys Topaz.",
                "claims": [
                    {"text": "TCS offers Full Stack AI Services.", "source_ids": ["c1"]},
                    {"text": "Infosys offers Infosys Topaz.", "source_ids": ["c2"]},
                ],
                "missing_information": [],
            },
            retrieved_chunks=[c_tcs, c_infy],
            coverage=cov,
        )
        self.assertTrue(verdict.passed)
        self.assertEqual(verdict.status, "PARTIALLY_ANSWERED")
        self.assertTrue(any("HCLTech" in m for m in verdict.missing_information))

    def test_ungrounded_number_in_claim_rejected(self) -> None:
        chunk = RetrievedChunk(
            chunk_id="c_hcl",
            doc_id="d_hcl",
            company="HCLTech",
            report_title="AR",
            financial_year="FY2026",
            pdf_page=4,
            chunk_text="HCLTech reported $620 million in Advanced AI revenue.",
        )
        cov = CoverageValidator().validate(["HCLTech"], {"HCLTech": [chunk]})
        ans_val = AnswerValidator(citation_validator=CitationValidator(metadata_store=None))
        verdict = ans_val.validate(
            question="What was HCLTech's Advanced AI revenue?",
            llm_payload={
                "status": "ANSWERED",
                "answer": "HCLTech reported $950 million in Advanced AI revenue.",
                "claims": [
                    {"text": "HCLTech reported $950 million in Advanced AI revenue.", "source_ids": ["c_hcl"]}
                ],
                "missing_information": [],
            },
            retrieved_chunks=[chunk],
            coverage=cov,
        )
        self.assertFalse(verdict.passed)
        self.assertEqual(verdict.status, "NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
