"""Validation Stage 5: Claim-level support, numeric grounding, and optional LLM verification."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rag.vector_retriever import RetrievedChunk
from validation.citation_validator import CitationValidator
from validation.coverage_validator import CoverageValidationResult

logger = logging.getLogger(__name__)

# Matches meaningful financial/statistical numbers (excluding 4-digit years like 2025/2026)
_SIGNIFICANT_NUM_RE = re.compile(r"\b(?!(?:19|20)\d{2}\b)\d+(?:,\d{2,3})*(?:\.\d+)?%?")


@dataclass
class AnswerValidationResult:
    """Final validation verdict for a generated structured answer."""

    passed: bool
    status: str  # ANSWERED | PARTIALLY_ANSWERED | NOT_FOUND
    answer: str
    claims: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    missing_information: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    verifier_notes: Optional[str] = None


def _normalize_number(num_str: str) -> str:
    return num_str.replace(",", "").strip()


class AnswerValidator:
    """Validates structured LLM JSON output against retrieved chunks and coverage."""

    def __init__(
        self,
        citation_validator: CitationValidator,
        enable_llm_verifier: bool = False,
        llm_client: Optional[Any] = None,
    ) -> None:
        self.citation_validator = citation_validator
        self.enable_llm_verifier = enable_llm_verifier
        self.llm_client = llm_client

    @staticmethod
    def _check_numeric_grounding(
        claims: List[Dict[str, Any]],
        chunks_by_id: Dict[str, RetrievedChunk],
    ) -> List[str]:
        """Verify that numeric figures cited in claims actually appear in their cited chunks."""
        errors: List[str] = []
        for idx, claim in enumerate(claims, start=1):
            claim_text = str(claim.get("text", ""))
            claim_nums = [_normalize_number(n) for n in _SIGNIFICANT_NUM_RE.findall(claim_text)]
            if not claim_nums:
                continue

            combined_source = " ".join(
                chunks_by_id[sid].chunk_text
                for sid in claim.get("source_ids", [])
                if sid in chunks_by_id
            )
            source_nums = {_normalize_number(n) for n in _SIGNIFICANT_NUM_RE.findall(combined_source)}
            source_clean = combined_source.replace(",", "")

            for num in claim_nums:
                num_bare = num.rstrip("%")
                if num not in source_nums and num_bare not in source_clean:
                    errors.append(
                        f"Claim #{idx} contains ungrounded number '{num}' not found in cited chunks."
                    )
        return errors

    def validate(
        self,
        question: str,
        llm_payload: Dict[str, Any],
        retrieved_chunks: List[RetrievedChunk],
        coverage: CoverageValidationResult,
    ) -> AnswerValidationResult:
        raw_status = str(llm_payload.get("status", "NOT_FOUND")).upper().strip()
        answer_text = str(llm_payload.get("answer", "")).strip()
        claims = llm_payload.get("claims") or []
        missing_info = list(llm_payload.get("missing_information") or [])

        for msg in coverage.missing_messages:
            if msg not in missing_info:
                missing_info.append(msg)

        if raw_status == "NOT_FOUND" or not answer_text:
            return AnswerValidationResult(
                passed=False,
                status="NOT_FOUND",
                answer="",
                missing_information=missing_info,
                errors=["LLM reported NOT_FOUND or empty answer."],
            )

        if not isinstance(claims, list) or not claims:
            return AnswerValidationResult(
                passed=False,
                status="NOT_FOUND",
                answer="",
                missing_information=missing_info,
                errors=["Structured answer lacked claim-level source_ids."],
            )

        # Stage 4: Deterministic citation resolution & verification
        cit_result = self.citation_validator.validate_and_resolve(claims, retrieved_chunks)
        if not cit_result.is_valid:
            return AnswerValidationResult(
                passed=False,
                status="NOT_FOUND",
                answer="",
                missing_information=missing_info,
                errors=cit_result.errors,
            )

        # Stage 5a: Deterministic numeric grounding check
        chunks_by_id = {c.chunk_id: c for c in retrieved_chunks}
        num_errors = self._check_numeric_grounding(claims, chunks_by_id)
        if num_errors:
            return AnswerValidationResult(
                passed=False,
                status="NOT_FOUND",
                answer="",
                missing_information=missing_info,
                errors=num_errors,
            )

        # Stage 5b: Optional secondary Gemini evidence verification call
        verifier_notes = None
        if self.enable_llm_verifier and self.llm_client is not None:
            try:
                chunk_dicts = {
                    cid: {
                        "company": ch.company,
                        "pdf_page": ch.pdf_page,
                        "chunk_text": ch.chunk_text,
                    }
                    for cid, ch in chunks_by_id.items()
                }
                verdict = self.llm_client.verify_claims(question, claims, chunk_dicts)
                verifier_notes = str(verdict.get("notes", ""))
                if not verdict.get("supported", False):
                    unsupported = verdict.get("unsupported_claims") or []
                    return AnswerValidationResult(
                        passed=False,
                        status="NOT_FOUND",
                        answer="",
                        missing_information=missing_info,
                        errors=[f"Secondary verifier flagged unsupported claims: {unsupported}"],
                        verifier_notes=verifier_notes,
                    )
            except Exception as exc:
                logger.warning("Optional LLM verifier skipped due to error: %s", exc)

        # Resolve final status: if any requested company is missing or missing_info is non-empty -> PARTIALLY_ANSWERED
        if not coverage.is_complete or missing_info or raw_status == "PARTIALLY_ANSWERED":
            final_status = "PARTIALLY_ANSWERED"
        else:
            final_status = "ANSWERED"

        return AnswerValidationResult(
            passed=True,
            status=final_status,
            answer=answer_text,
            claims=claims,
            citations=cit_result.citations,
            missing_information=missing_info,
            errors=[],
            verifier_notes=verifier_notes,
        )
