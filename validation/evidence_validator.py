"""Validation Stages 1 & 2: Retrieval relevance and evidence sufficiency checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from rag.query_analyzer import QueryAnalysis
from rag.vector_retriever import RetrievedChunk

_STOPWORDS: Set[str] = {
    "what", "was", "were", "is", "are", "the", "of", "in", "for", "to", "and", "or",
    "a", "an", "by", "on", "at", "its", "their", "does", "do", "did", "has", "have",
    "had", "about", "from", "with", "how", "which", "who", "when", "where", "report",
    "annual", "company", "companies", "reported", "financial", "year", "discuss",
    "disclosed", "major", "compare", "between", "all", "three",
}

_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|crores?|lakhs?|million|billion|mn|bn|employees?|people)?\b", re.IGNORECASE)


def _content_terms(text: str) -> Set[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}


@dataclass
class EvidenceValidationResult:
    """Outcome of Stages 1 & 2 evidence validation."""

    is_sufficient: bool
    accepted_chunks: List[RetrievedChunk] = field(default_factory=list)
    rejected_chunks: List[Dict[str, str]] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


class EvidenceValidator:
    """Validates retrieval relevance, metadata correctness, and factual sufficiency."""

    def __init__(
        self,
        min_rrf_score: float = 0.008,
        min_vector_score: float = 0.30,
        min_keyword_overlap: float = 0.15,
    ) -> None:
        self.min_rrf_score = min_rrf_score
        self.min_vector_score = min_vector_score
        self.min_keyword_overlap = min_keyword_overlap

    def validate(
        self,
        analysis: QueryAnalysis,
        chunks: List[RetrievedChunk],
        expected_company: Optional[str] = None,
    ) -> EvidenceValidationResult:
        if not chunks:
            return EvidenceValidationResult(
                is_sufficient=False,
                reasons=["No chunks retrieved for this query scope."],
            )

        query_terms = _content_terms(analysis.original_question)
        # Remove company names from query_terms so matching only the company name does not pass
        for comp in analysis.companies:
            query_terms -= _content_terms(comp)

        accepted: List[RetrievedChunk] = []
        rejected: List[Dict[str, str]] = []

        for chunk in chunks:
            # 1. Strict company metadata verification
            if expected_company and chunk.company.lower() != expected_company.lower():
                rejected.append(
                    {"chunk_id": chunk.chunk_id, "reason": f"Company mismatch ({chunk.company} != {expected_company})"}
                )
                continue

            # 2. Strict financial year verification when requested
            if analysis.financial_year and chunk.financial_year.lower() != analysis.financial_year.lower():
                rejected.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "reason": f"Financial year mismatch ({chunk.financial_year} != {analysis.financial_year})",
                    }
                )
                continue

            # 3. Combined semantic + lexical relevance (never rely on similarity score alone)
            chunk_terms = _content_terms(chunk.chunk_text)
            overlap = (len(query_terms & chunk_terms) / len(query_terms)) if query_terms else 1.0

            vector_ok = (chunk.vector_score is not None) and (chunk.vector_score >= self.min_vector_score)
            bm25_ok = (chunk.bm25_score is not None) and (chunk.bm25_score > 0.0)
            rrf_ok = chunk.rrf_score >= self.min_rrf_score

            if not (rrf_ok and (overlap >= self.min_keyword_overlap or (vector_ok and bm25_ok))):
                rejected.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "reason": (
                            f"Low relevance (rrf={chunk.rrf_score:.4f}, "
                            f"overlap={overlap:.2f}, vec={chunk.vector_score})"
                        ),
                    }
                )
                continue

            accepted.append(chunk)

        if not accepted:
            return EvidenceValidationResult(
                is_sufficient=False,
                rejected_chunks=rejected,
                reasons=["Retrieved passages failed relevance or metadata checks."],
            )

        # Stage 2: Evidence sufficiency for numerical fact queries
        if analysis.is_numerical:
            has_numeric_evidence = False
            for ch in accepted:
                # Strip FY years like 2025/2026 so year strings alone don't count as numeric facts
                text_wo_years = re.sub(r"\b(?:FY\s*)?20\d{2}(?:[-–]\d{2,4})?\b", "", ch.chunk_text)
                if _NUMBER_TOKEN_RE.search(text_wo_years):
                    has_numeric_evidence = True
                    break
            if not has_numeric_evidence:
                return EvidenceValidationResult(
                    is_sufficient=False,
                    accepted_chunks=[],
                    rejected_chunks=rejected,
                    reasons=[
                        "Numerical fact requested, but retrieved passages contain only qualitative statements without verifiable figures."
                    ],
                )

        return EvidenceValidationResult(
            is_sufficient=True,
            accepted_chunks=accepted,
            rejected_chunks=rejected,
            reasons=[],
        )
