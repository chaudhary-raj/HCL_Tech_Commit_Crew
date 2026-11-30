"""Semantic vector retriever backed by FAISS VectorStore."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rag.vector_store import VectorStore


@dataclass
class RetrievedChunk:
    """Standardized retrieved chunk with retrieval transparency metadata."""

    chunk_id: str
    doc_id: str
    company: str
    report_title: str
    financial_year: str
    pdf_page: int
    pdf_pages: List[int] = field(default_factory=list)
    printed_page: Optional[str] = None
    printed_pages: List[str] = field(default_factory=list)
    section: str = "General"
    chunk_text: str = ""
    vector_rank: Optional[int] = None
    vector_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None

    @classmethod
    def from_chunk_dict(cls, data: Dict[str, Any]) -> "RetrievedChunk":
        return cls(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            company=data["company"],
            report_title=data["report_title"],
            financial_year=data["financial_year"],
            pdf_page=int(data["pdf_page"]),
            pdf_pages=list(data.get("pdf_pages") or [int(data["pdf_page"])]),
            printed_page=data.get("printed_page"),
            printed_pages=list(data.get("printed_pages") or []),
            section=data.get("section") or "General",
            chunk_text=data["chunk_text"],
        )

    def to_debug_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "company": self.company,
            "report_title": self.report_title,
            "financial_year": self.financial_year,
            "pdf_page": self.pdf_page,
            "printed_page": self.printed_page,
            "section": self.section,
            "vector_rank": self.vector_rank,
            "vector_score": round(self.vector_score, 4) if self.vector_score is not None else None,
            "bm25_rank": self.bm25_rank,
            "bm25_score": round(self.bm25_score, 4) if self.bm25_score is not None else None,
            "rrf_score": round(self.rrf_score, 6),
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score is not None else None,
            "excerpt": self.chunk_text[:400],
        }


class VectorRetriever:
    """Retrieves semantically similar chunks from the FAISS vector store."""

    def __init__(self, vector_store: VectorStore, embedder: Any) -> None:
        self.vector_store = vector_store
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        company: Optional[str] = None,
        financial_year: Optional[str] = None,
        report_title: Optional[str] = None,
        section: Optional[str] = None,
        pdf_page: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        query_vec = self.embedder.embed_query(query)
        matches = self.vector_store.search(
            query_vector=query_vec,
            top_k=top_k,
            company=company,
            financial_year=financial_year,
            report_title=report_title,
            section=section,
            pdf_page=pdf_page,
        )
        results: List[RetrievedChunk] = []
        for rank, (chunk_dict, score) in enumerate(matches, start=1):
            item = RetrievedChunk.from_chunk_dict(chunk_dict)
            item.vector_rank = rank
            item.vector_score = float(score)
            results.append(item)
        return results
