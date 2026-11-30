"""Validation Stage 3: Per-company evidence coverage checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from rag.vector_retriever import RetrievedChunk


@dataclass
class CoverageValidationResult:
    """Tracks which requested companies have verified supporting evidence."""

    requested_companies: List[str] = field(default_factory=list)
    covered_companies: List[str] = field(default_factory=list)
    missing_companies: List[str] = field(default_factory=list)
    is_complete: bool = True
    has_any_coverage: bool = True
    missing_messages: List[str] = field(default_factory=list)


class CoverageValidator:
    """Ensures multi-company queries disclose any company lacking verified evidence."""

    def validate(
        self,
        requested_companies: List[str],
        validated_by_company: Dict[str, List[RetrievedChunk]],
    ) -> CoverageValidationResult:
        if not requested_companies:
            all_chunks = [ch for lst in validated_by_company.values() for ch in lst]
            covered = sorted({ch.company for ch in all_chunks})
            return CoverageValidationResult(
                requested_companies=[],
                covered_companies=covered,
                missing_companies=[],
                is_complete=bool(all_chunks),
                has_any_coverage=bool(all_chunks),
            )

        covered: List[str] = []
        missing: List[str] = []
        missing_messages: List[str] = []

        for comp in requested_companies:
            chunks = validated_by_company.get(comp, [])
            if chunks:
                covered.append(comp)
            else:
                missing.append(comp)
                missing_messages.append(
                    f"No sufficient verified evidence found in the ingested annual report(s) for {comp}."
                )

        return CoverageValidationResult(
            requested_companies=requested_companies,
            covered_companies=covered,
            missing_companies=missing,
            is_complete=(len(missing) == 0 and len(covered) > 0),
            has_any_coverage=(len(covered) > 0),
            missing_messages=missing_messages,
        )
