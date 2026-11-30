"""Hybrid retriever combining FAISS semantic search and BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Dict, List, Optional

from rag.keyword_retriever import KeywordRetriever
from rag.reranker import CrossEncoderReranker
from rag.vector_retriever import RetrievedChunk, VectorRetriever


def reciprocal_rank_fusion(
    vector_results: List[RetrievedChunk],
    bm25_results: List[RetrievedChunk],
    rrf_k: int = 60,
) -> List[RetrievedChunk]:
    """Fuse vector and BM25 rankings using RRF_score(d) = sum(1 / (k + rank_i(d)))."""
    merged: Dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(vector_results, start=1):
        chunk.vector_rank = rank
        chunk.rrf_score = 1.0 / (rrf_k + rank)
        merged[chunk.chunk_id] = chunk

    for rank, chunk in enumerate(bm25_results, start=1):
        score_add = 1.0 / (rrf_k + rank)
        if chunk.chunk_id in merged:
            existing = merged[chunk.chunk_id]
            existing.bm25_rank = rank
            existing.bm25_score = chunk.bm25_score
            existing.rrf_score += score_add
        else:
            chunk.bm25_rank = rank
            chunk.rrf_score = score_add
            merged[chunk.chunk_id] = chunk

    return sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)


class HybridRetriever:
    """Executes FAISS + BM25 + RRF (+ optional reranking) with strict company isolation."""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        keyword_retriever: KeywordRetriever,
        reranker: Optional[CrossEncoderReranker] = None,
        vector_top_k: int = 8,
        bm25_top_k: int = 8,
        final_top_k: int = 6,
        rrf_k: int = 60,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.keyword_retriever = keyword_retriever
        self.reranker = reranker
        self.vector_top_k = vector_top_k
        self.bm25_top_k = bm25_top_k
        self.final_top_k = final_top_k
        self.rrf_k = rrf_k

    def retrieve_single_scope(
        self,
        query: str,
        company: Optional[str] = None,
        financial_year: Optional[str] = None,
        report_title: Optional[str] = None,
        section: Optional[str] = None,
        pdf_page: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Run hybrid retrieval within a single metadata scope."""
        limit = top_k or self.final_top_k
        vec_hits = self.vector_retriever.retrieve(
            query=query,
            top_k=self.vector_top_k,
            company=company,
            financial_year=financial_year,
            report_title=report_title,
            section=section,
            pdf_page=pdf_page,
        )
        bm25_hits = self.keyword_retriever.retrieve(
            query=query,
            top_k=self.bm25_top_k,
            company=company,
            financial_year=financial_year,
            report_title=report_title,
            section=section,
            pdf_page=pdf_page,
        )
        fused = reciprocal_rank_fusion(vec_hits, bm25_hits, rrf_k=self.rrf_k)
        if self.reranker and self.reranker.enabled:
            fused = self.reranker.rerank(query, fused, top_k=limit)
        else:
            fused = fused[:limit]
        return fused

    def retrieve(
        self,
        query: str,
        companies: Optional[List[str]] = None,
        financial_year: Optional[str] = None,
        report_title: Optional[str] = None,
        section: Optional[str] = None,
        pdf_page: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, List[RetrievedChunk]]:
        """Retrieve evidence isolated per company when multiple companies are requested.

        Returns a dict mapping company_name (or 'ALL' when unscoped) -> list of RetrievedChunk.
        """
        if companies:
            per_company_k = max(3, (top_k or self.final_top_k) // max(1, len(companies)) + 2)
            results: Dict[str, List[RetrievedChunk]] = {}
            for comp in companies:
                results[comp] = self.retrieve_single_scope(
                    query=query,
                    company=comp,
                    financial_year=financial_year,
                    report_title=report_title,
                    section=section,
                    pdf_page=pdf_page,
                    top_k=per_company_k,
                )
            return results

        return {
            "ALL": self.retrieve_single_scope(
                query=query,
                company=None,
                financial_year=financial_year,
                report_title=report_title,
                section=section,
                pdf_page=pdf_page,
                top_k=top_k or self.final_top_k,
            )
        }
