"""BM25 keyword retriever using rank-bm25 (with pure-Python Okapi BM25 fallback)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional

from rag.vector_retriever import RetrievedChunk
from storage.metadata_store import MetadataStore

_TOKEN_RE = re.compile(r"[a-zA-Z0-9%₹$€£]+(?:[.\-/][a-zA-Z0-9%]+)*")


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text while preserving numbers, percentages, and financial terms."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class _FallbackBM25Okapi:
    """Exact Okapi BM25 implementation used only if rank-bm25 is not installed."""

    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus)
        self.doc_freqs: List[Counter[str]] = [Counter(doc) for doc in corpus]
        self.doc_lens = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_lens) / self.doc_count) if self.doc_count else 0.0

        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1
        self.idf: Dict[str, float] = {
            term: math.log((self.doc_count - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def get_scores(self, query_tokens: List[str]) -> List[float]:
        scores: List[float] = []
        for idx, freq in enumerate(self.doc_freqs):
            score = 0.0
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl)) if self.avgdl > 0 else 1.0
            for term in query_tokens:
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            scores.append(score)
        return scores


class KeywordRetriever:
    """BM25 keyword retriever with exact financial-term preservation and metadata filtering."""

    def __init__(self, metadata_store: MetadataStore) -> None:
        self.metadata_store = metadata_store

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
        chunks = self.metadata_store.list_chunks(
            company=company,
            financial_year=financial_year,
            report_title=report_title,
            section=section,
            pdf_page=pdf_page,
        )
        if not chunks:
            return []

        tokenized_corpus = [tokenize_for_bm25(c["chunk_text"]) for c in chunks]
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            bm25 = BM25Okapi(tokenized_corpus)
        except ImportError:
            bm25 = _FallbackBM25Okapi(tokenized_corpus)

        scores = bm25.get_scores(query_tokens)
        scored_pairs = sorted(
            [(idx, float(sc)) for idx, sc in enumerate(scores) if float(sc) > 0.0],
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        results: List[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(scored_pairs, start=1):
            item = RetrievedChunk.from_chunk_dict(chunks[idx])
            item.bm25_rank = rank
            item.bm25_score = score
            results.append(item)
        return results
