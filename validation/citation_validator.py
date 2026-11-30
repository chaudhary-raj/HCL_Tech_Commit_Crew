"""Validation Stage 4: Deterministic citation resolution and anti-fabrication checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rag.vector_retriever import RetrievedChunk
from storage.metadata_store import MetadataStore


@dataclass
class CitationValidationResult:
    """Validated citations resolved deterministically from actual retrieved chunk IDs."""

    is_valid: bool
    citations: List[Dict[str, Any]] = field(default_factory=list)
    invalid_source_ids: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class CitationValidator:
    """Resolves source_ids into authoritative citations and rejects invented references."""

    def __init__(self, metadata_store: Optional[MetadataStore] = None) -> None:
        self.metadata_store = metadata_store

    def validate_and_resolve(
        self,
        claims: List[Dict[str, Any]],
        retrieved_chunks: List[RetrievedChunk],
    ) -> CitationValidationResult:
        retrieved_map: Dict[str, RetrievedChunk] = {c.chunk_id: c for c in retrieved_chunks}
        seen_chunk_ids: set[str] = set()
        resolved_citations: List[Dict[str, Any]] = []
        invalid_ids: List[str] = []
        errors: List[str] = []

        if not claims:
            return CitationValidationResult(
                is_valid=False,
                errors=["No factual claims with source IDs were provided."],
            )

        for idx, claim in enumerate(claims):
            source_ids = claim.get("source_ids") or []
            if not isinstance(source_ids, list) or not source_ids:
                errors.append(f"Claim #{idx + 1} has no source_ids.")
                continue

            for sid in source_ids:
                if sid not in retrieved_map:
                    invalid_ids.append(str(sid))
                    errors.append(f"Invented or unretrieved source_id rejected: {sid}")
                    continue

                chunk = retrieved_map[sid]
                # Cross-check against MetadataStore when available
                if self.metadata_store is not None:
                    db_chunk = self.metadata_store.get_chunk(sid)
                    if db_chunk is None:
                        invalid_ids.append(str(sid))
                        errors.append(f"source_id {sid} does not exist in MetadataStore.")
                        continue
                    if (
                        db_chunk["company"] != chunk.company
                        or int(db_chunk["pdf_page"]) != int(chunk.pdf_page)
                        or db_chunk["doc_id"] != chunk.doc_id
                    ):
                        invalid_ids.append(str(sid))
                        errors.append(f"Metadata integrity mismatch for chunk {sid}.")
                        continue

                if sid not in seen_chunk_ids:
                    seen_chunk_ids.add(sid)
                    doc_path = None
                    if self.metadata_store is not None:
                        doc = self.metadata_store.get_document(chunk.doc_id)
                        doc_path = doc.get("file_path") if doc else None

                    resolved_citations.append(
                        {
                            "company": chunk.company,
                            "report_title": chunk.report_title,
                            "financial_year": chunk.financial_year,
                            "pdf_page": chunk.pdf_page,
                            "pdf_pages": chunk.pdf_pages,
                            "printed_page": chunk.printed_page,
                            "section": chunk.section,
                            "chunk_id": chunk.chunk_id,
                            "doc_id": chunk.doc_id,
                            "file_path": doc_path,
                            "supporting_text": chunk.chunk_text,
                        }
                    )

        is_valid = len(errors) == 0 and len(resolved_citations) > 0
        return CitationValidationResult(
            is_valid=is_valid,
            citations=resolved_citations,
            invalid_source_ids=invalid_ids,
            errors=errors,
        )
