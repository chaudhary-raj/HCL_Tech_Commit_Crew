"""End-to-end R2 RAG Answer Generation workflow with strict multi-stage validation."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from config import Settings
from llm.openrouter_client import OpenRouterClient, OpenRouterClientError
from rag.hybrid_retriever import HybridRetriever
from rag.query_analyzer import QueryAnalysis, QueryAnalyzer
from rag.refusal_handler import RefusalHandler
from rag.vector_retriever import RetrievedChunk
from storage.metadata_store import MetadataStore
from validation.answer_validator import AnswerValidator
from validation.citation_validator import CitationValidator
from validation.coverage_validator import CoverageValidator
from validation.evidence_validator import EvidenceValidator

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """Orchestrates query analysis, hybrid retrieval, validation, OpenRouter generation, and refusal."""

    def __init__(
        self,
        settings: Settings,
        metadata_store: MetadataStore,
        hybrid_retriever: HybridRetriever,
        llm_client: OpenRouterClient,
    ) -> None:
        self.settings = settings
        self.metadata_store = metadata_store
        self.hybrid_retriever = hybrid_retriever
        self.llm_client = llm_client

        self.evidence_validator = EvidenceValidator(
            min_rrf_score=settings.min_rrf_score,
            min_vector_score=settings.min_vector_score,
            min_keyword_overlap=settings.min_keyword_overlap,
        )
        self.coverage_validator = CoverageValidator()
        self.citation_validator = CitationValidator(metadata_store=metadata_store)
        self.answer_validator = AnswerValidator(
            citation_validator=self.citation_validator,
            enable_llm_verifier=settings.enable_llm_verifier,
            llm_client=llm_client if settings.enable_llm_verifier else None,
        )

    def analyze_query(
        self,
        question: str,
        companies: Optional[List[str]] = None,
        financial_year: Optional[str] = None,
    ) -> QueryAnalysis:
        available_companies = self.metadata_store.get_available_companies()
        available_years = self.metadata_store.get_available_financial_years()
        analyzer = QueryAnalyzer(available_companies, available_years)
        return analyzer.analyze(
            question=question,
            explicit_companies=companies,
            explicit_financial_year=financial_year,
        )

    def retrieve_and_validate_evidence(
        self,
        analysis: QueryAnalysis,
        top_k: Optional[int] = None,
    ) -> tuple[Dict[str, List[RetrievedChunk]], List[RetrievedChunk], List[str]]:
        """Run hybrid retrieval + Stages 1 & 2 evidence validation per company scope."""
        raw_by_scope = self.hybrid_retriever.retrieve(
            query=analysis.original_question,
            companies=analysis.companies or None,
            financial_year=analysis.financial_year,
            top_k=top_k,
        )

        validated_by_scope: Dict[str, List[RetrievedChunk]] = {}
        all_raw: List[RetrievedChunk] = []
        validation_notes: List[str] = []

        for scope_key, chunks in raw_by_scope.items():
            all_raw.extend(chunks)
            expected_company = None if scope_key == "ALL" else scope_key
            ev_result = self.evidence_validator.validate(
                analysis=analysis,
                chunks=chunks,
                expected_company=expected_company,
            )
            if ev_result.is_sufficient:
                validated_by_scope[scope_key] = ev_result.accepted_chunks
            else:
                validated_by_scope[scope_key] = []
                for reason in ev_result.reasons:
                    validation_notes.append(f"[{scope_key}] {reason}")

        return validated_by_scope, all_raw, validation_notes

    def answer_question(
        self,
        question: str,
        companies: Optional[List[str]] = None,
        financial_year: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute the full R2 RAG pipeline and return a verified, citation-backed response."""
        t0 = time.perf_counter()

        # 1. Query Understanding
        analysis = self.analyze_query(question, companies=companies, financial_year=financial_year)

        if analysis.is_unsupported:
            resp = RefusalHandler.build_not_found(
                reason=analysis.unsupported_reason,
                validation_summary={
                    "passed": False,
                    "stage": "query_analysis",
                    "query_type": analysis.query_type,
                    "reason": analysis.unsupported_reason,
                },
            )
            resp["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return resp

        if analysis.needs_clarification and analysis.clarification_message:
            resp = RefusalHandler.build_clarification_needed(analysis.clarification_message)
            resp["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return resp

        # 2. Hybrid Retrieval + Stages 1 & 2 Evidence Validation
        validated_by_scope, all_raw, ev_notes = self.retrieve_and_validate_evidence(analysis)
        debug_payload = [ch.to_debug_dict() for ch in all_raw]

        # 3. Stage 3: Company Coverage Validation
        coverage = self.coverage_validator.validate(
            requested_companies=analysis.companies,
            validated_by_company=validated_by_scope,
        )

        if not coverage.has_any_coverage:
            resp = RefusalHandler.build_not_found(
                reason="; ".join(ev_notes) if ev_notes else "Insufficient verified evidence.",
                missing_information=coverage.missing_messages,
                retrieval_debug=debug_payload,
                validation_summary={
                    "passed": False,
                    "stage": "evidence_and_coverage",
                    "covered_companies": coverage.covered_companies,
                    "missing_companies": coverage.missing_companies,
                    "notes": ev_notes,
                },
            )
            resp["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return resp

        accepted_chunks: List[RetrievedChunk] = [
            ch for chunk_list in validated_by_scope.values() for ch in chunk_list
        ]

        # 4. OpenRouter Answer Generation + Stages 4 & 5 Claim & Citation Validation (with 1 broader retry)
        for attempt in range(2):
            evidence_dicts = [
                {
                    "chunk_id": ch.chunk_id,
                    "company": ch.company,
                    "report_title": ch.report_title,
                    "financial_year": ch.financial_year,
                    "pdf_page": ch.pdf_page,
                    "printed_page": ch.printed_page,
                    "section": ch.section,
                    "chunk_text": ch.chunk_text,
                }
                for ch in accepted_chunks
            ]
            try:
                llm_payload = self.llm_client.generate_grounded_answer(
                    question=analysis.original_question,
                    evidence_chunks=evidence_dicts,
                    missing_companies=coverage.missing_companies or None,
                )
            except OpenRouterClientError as exc:
                logger.error("OpenRouter API error: %s", exc)
                raise

            val_result = self.answer_validator.validate(
                question=analysis.original_question,
                llm_payload=llm_payload,
                retrieved_chunks=accepted_chunks,
                coverage=coverage,
            )

            if val_result.passed:
                return {
                    "status": val_result.status,
                    "answer": val_result.answer,
                    "claims": val_result.claims,
                    "citations": val_result.citations,
                    "missing_information": val_result.missing_information,
                    "retrieval_debug": debug_payload,
                    "validation_summary": {
                        "passed": True,
                        "stage": "complete",
                        "covered_companies": coverage.covered_companies,
                        "missing_companies": coverage.missing_companies,
                        "verifier_notes": val_result.verifier_notes,
                    },
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }

            logger.warning(
                "Answer validation failed on attempt %d: %s", attempt + 1, val_result.errors
            )
            if attempt == 0:
                expanded_k = self.settings.final_top_k + 4
                validated_by_scope, all_raw, ev_notes = self.retrieve_and_validate_evidence(
                    analysis, top_k=expanded_k
                )
                debug_payload = [ch.to_debug_dict() for ch in all_raw]
                accepted_chunks = [
                    ch for chunk_list in validated_by_scope.values() for ch in chunk_list
                ]
                if not accepted_chunks:
                    break

        resp = RefusalHandler.build_not_found(
            reason="Generated answer failed strict citation or claim-level evidence validation.",
            missing_information=coverage.missing_messages,
            retrieval_debug=debug_payload,
            validation_summary={
                "passed": False,
                "stage": "claim_and_citation_validation",
                "errors": val_result.errors,
            },
        )
        resp["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return resp
