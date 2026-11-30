"""Optional cross-encoder reranker (disabled by default to avoid unnecessary latency)."""

from __future__ import annotations

import logging
from typing import List, Optional

from rag.vector_retriever import RetrievedChunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Optional cross-encoder reranking stage for fused retrieval candidates."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        enabled: bool = False,
    ) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            logger.info("Loading cross-encoder reranker: %s", self.model_name)
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        if not self.enabled or len(candidates) <= 1:
            return candidates[:top_k] if top_k else candidates

        try:
            model = self._load()
            pairs = [(query, c.chunk_text) for c in candidates]
            scores = model.predict(pairs)
            for chunk, score in zip(candidates, scores):
                chunk.rerank_score = float(score)
            ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
            return ranked[:top_k] if top_k else ranked
        except Exception as exc:
            logger.warning("Reranker failed (%s); preserving RRF ranking.", exc)
            return candidates[:top_k] if top_k else candidates
