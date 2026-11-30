"""Local Sentence Transformers embedding wrapper with L2 normalization."""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Generates L2-normalized embeddings using a local Sentence Transformers model."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for local embeddings. "
                    "Install dependencies with: pip install -r requirements.txt"
                ) from exc
            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @staticmethod
    def normalize(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize embedding vectors to unit length for inner-product cosine similarity."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (arr / norms).astype(np.float32)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Encode document chunks into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._load()
        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return self.normalize(embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a search query with BGE query instruction prefix when applicable."""
        text = query.strip()
        if "bge" in self.model_name.lower() and not text.startswith("Represent this sentence"):
            text = f"Represent this sentence for searching relevant passages: {text}"
        vec = self.embed_texts([text])
        return vec[0]
