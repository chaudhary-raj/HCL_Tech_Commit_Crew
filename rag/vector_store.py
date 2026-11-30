"""Persistent Qdrant vector store (Cloud/Remote or local on-disk) with metadata filtering."""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from rag.embeddings import EmbeddingModel
from storage.metadata_store import MetadataStore

logger = logging.getLogger(__name__)


def chunk_id_to_point_uuid(chunk_id: str) -> str:
    """Deterministically convert a chunk_id into a valid Qdrant UUID string."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"annual-report-rag:{chunk_id}"))


class VectorStore:
    """Manages a persistent Qdrant collection with payload filtering and incremental upserts.

    Connection priority:
      1. Remote / Qdrant Cloud when `qdrant_url` is set (`QDRANT_URL` + optional `QDRANT_API_KEY`).
      2. Local persistent on-disk Qdrant at `<index_dir>/qdrant` when `qdrant_url` is unset.
      3. Offline NumPy inner-product fallback only when `qdrant-client` is not installed.
    """

    def __init__(
        self,
        index_dir: str | Path,
        metadata_store: MetadataStore,
        embedder: Any,
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
        collection_name: str = "annual_reports_r2",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.local_qdrant_path = self.index_dir / "qdrant"
        self.metadata_store = metadata_store
        self.embedder = embedder
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        self.collection_name = collection_name

        # Fallback files used only if qdrant-client is absent (e.g., offline unit test sandbox)
        self.mapping_path = self.index_dir / "vector_id_map.json"
        self.numpy_fallback_path = self.index_dir / "vectors.npy"
        self._vectors: Optional[np.ndarray] = None
        self._id_map: List[str] = []

        self._qdrant_models = None
        self._client = self._init_qdrant_client()

    def _init_qdrant_client(self) -> Any:
        try:
            from qdrant_client import QdrantClient, models  # type: ignore

            self._qdrant_models = models
            if self.qdrant_url:
                logger.info("Connecting to Qdrant server at %s", self.qdrant_url)
                return QdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key)
            self.local_qdrant_path.mkdir(parents=True, exist_ok=True)
            logger.info("Using local persistent Qdrant storage at %s", self.local_qdrant_path)
            return QdrantClient(path=str(self.local_qdrant_path))
        except ImportError:
            logger.warning("qdrant-client not installed; using local NumPy cosine fallback.")
            return None

    @property
    def backend_name(self) -> str:
        if self._client is not None:
            return "qdrant_cloud" if self.qdrant_url else "qdrant_local"
        return "numpy_fallback"

    @property
    def is_ready(self) -> bool:
        if self._client is not None:
            try:
                if not self._client.collection_exists(self.collection_name):
                    return False
                info = self._client.get_collection(self.collection_name)
                return (info.points_count or 0) > 0
            except Exception:
                return False
        if self._id_map and self._vectors is not None:
            return True
        return self.mapping_path.exists() and self.numpy_fallback_path.exists()

    def load(self) -> bool:
        """Verify Qdrant collection exists (or load NumPy fallback from disk)."""
        if self._client is not None:
            return self.is_ready
        if not self.mapping_path.exists() or not self.numpy_fallback_path.exists():
            return False
        self._id_map = json.loads(self.mapping_path.read_text(encoding="utf-8"))
        self._vectors = np.load(str(self.numpy_fallback_path))
        return True

    def _ensure_collection(self, vector_dim: int) -> None:
        assert self._client is not None and self._qdrant_models is not None
        models = self._qdrant_models
        if not self._client.collection_exists(self.collection_name):
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_dim,
                    distance=models.Distance.COSINE,
                ),
            )
            # Create payload indexes for fast metadata filtering (required on Qdrant Cloud)
            for field_name, schema in (
                ("company_lower", models.PayloadSchemaType.KEYWORD),
                ("financial_year_lower", models.PayloadSchemaType.KEYWORD),
                ("pdf_pages", models.PayloadSchemaType.INTEGER),
            ):
                try:
                    self._client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=schema,
                    )
                except Exception as exc:
                    logger.debug("Payload index creation skipped for %s: %s", field_name, exc)

    def index_chunks_incremental(self, batch_size: int = 128) -> Dict[str, Any]:
        """Embed and upsert only chunks that have not yet been indexed."""
        unindexed = self.metadata_store.get_unindexed_chunks()
        if not unindexed:
            total = self._count_points()
            logger.info("All chunks are already indexed (%d total).", total)
            return {"indexed_new": 0, "total_vectors": total, "backend": self.backend_name}

        texts = [c["chunk_text"] for c in unindexed]
        vectors = EmbeddingModel.normalize(self.embedder.embed_texts(texts))
        dim = int(vectors.shape[1])

        if self._client is not None and self._qdrant_models is not None:
            models = self._qdrant_models
            self._ensure_collection(dim)
            new_mapping: Dict[str, int] = {}
            base_id = self._count_points()

            for start in range(0, len(unindexed), batch_size):
                batch_chunks = unindexed[start : start + batch_size]
                batch_vecs = vectors[start : start + batch_size]
                points = []
                for offset, (chunk, vec) in enumerate(zip(batch_chunks, batch_vecs)):
                    point_uuid = chunk_id_to_point_uuid(chunk["chunk_id"])
                    points.append(
                        models.PointStruct(
                            id=point_uuid,
                            vector=vec.tolist(),
                            payload={
                                "chunk_id": chunk["chunk_id"],
                                "doc_id": chunk["doc_id"],
                                "company": chunk["company"],
                                "company_lower": chunk["company"].lower(),
                                "report_title": chunk["report_title"],
                                "financial_year": chunk["financial_year"],
                                "financial_year_lower": chunk["financial_year"].lower(),
                                "pdf_page": int(chunk["pdf_page"]),
                                "pdf_pages": [int(p) for p in chunk.get("pdf_pages", [chunk["pdf_page"]])],
                                "printed_page": chunk.get("printed_page"),
                                "section": chunk.get("section", "General"),
                            },
                        )
                    )
                    new_mapping[chunk["chunk_id"]] = base_id + start + offset

                self._client.upsert(collection_name=self.collection_name, points=points, wait=True)

            self.metadata_store.update_chunk_vector_ids(new_mapping)
        else:
            # Offline NumPy fallback
            if self._vectors is None and self.numpy_fallback_path.exists():
                self.load()
            start_id = len(self._id_map)
            self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])
            new_mapping = {}
            for offset, chunk in enumerate(unindexed):
                vid = start_id + offset
                self._id_map.append(chunk["chunk_id"])
                new_mapping[chunk["chunk_id"]] = vid
            self.metadata_store.update_chunk_vector_ids(new_mapping)
            self.mapping_path.write_text(json.dumps(self._id_map, indent=2), encoding="utf-8")
            np.save(str(self.numpy_fallback_path), self._vectors)

        for doc_id in {c["doc_id"] for c in unindexed}:
            self.metadata_store.update_document_status(doc_id, "INDEXED")

        total = self._count_points()
        logger.info("Incrementally indexed %d new chunks into %s (total=%d).", len(unindexed), self.backend_name, total)
        return {"indexed_new": len(unindexed), "total_vectors": total, "backend": self.backend_name}

    def rebuild(self) -> Dict[str, Any]:
        """Delete existing Qdrant collection and rebuild from all chunks in MetadataStore."""
        self.metadata_store.reset_vector_ids()
        if self._client is not None:
            if self._client.collection_exists(self.collection_name):
                self._client.delete_collection(self.collection_name)
        else:
            self._vectors = None
            self._id_map = []
            for path in (self.mapping_path, self.numpy_fallback_path):
                if path.exists():
                    path.unlink()
        return self.index_chunks_incremental()

    def _count_points(self) -> int:
        if self._client is not None:
            try:
                if not self._client.collection_exists(self.collection_name):
                    return 0
                return int(self._client.get_collection(self.collection_name).points_count or 0)
            except Exception:
                return 0
        return len(self._id_map)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 8,
        company: Optional[str] = None,
        financial_year: Optional[str] = None,
        report_title: Optional[str] = None,
        section: Optional[str] = None,
        pdf_page: Optional[int] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Search Qdrant by cosine similarity with strict payload metadata filtering."""
        q = EmbeddingModel.normalize(query_vector)[0]

        if self._client is not None and self._qdrant_models is not None:
            if not self.is_ready:
                raise RuntimeError("Qdrant collection is empty or missing. Run ingestion first.")

            models = self._qdrant_models
            must_conditions = []
            if company:
                must_conditions.append(
                    models.FieldCondition(
                        key="company_lower",
                        match=models.MatchValue(value=company.lower()),
                    )
                )
            if financial_year:
                must_conditions.append(
                    models.FieldCondition(
                        key="financial_year_lower",
                        match=models.MatchValue(value=financial_year.lower()),
                    )
                )
            if pdf_page is not None:
                must_conditions.append(
                    models.FieldCondition(
                        key="pdf_pages",
                        match=models.MatchValue(value=int(pdf_page)),
                    )
                )

            query_filter = models.Filter(must=must_conditions) if must_conditions else None
            post_filter_needed = bool(report_title or section)
            fetch_limit = max(top_k * 4, 32) if post_filter_needed else top_k

            response = self._client.query_points(
                collection_name=self.collection_name,
                query=q.tolist(),
                query_filter=query_filter,
                limit=fetch_limit,
                with_payload=True,
            )
            hits = response.points or []
            chunk_ids = [str(p.payload["chunk_id"]) for p in hits if p.payload and "chunk_id" in p.payload]
            chunks_by_id = self.metadata_store.get_chunks_by_ids(chunk_ids)

            results: List[Tuple[Dict[str, Any], float]] = []
            for pt in hits:
                cid = str((pt.payload or {}).get("chunk_id", ""))
                chunk = chunks_by_id.get(cid)
                if not chunk:
                    continue
                if report_title and report_title.lower() not in chunk["report_title"].lower():
                    continue
                if section and section.lower() not in chunk["section"].lower():
                    continue
                results.append((chunk, float(pt.score)))
                if len(results) >= top_k:
                    break
            return results

        # Offline NumPy fallback
        if self._vectors is None and not self.load():
            raise RuntimeError("Vector index not found. Run document ingestion and indexing first.")
        total = len(self._id_map)
        if total == 0 or self._vectors is None:
            return []

        has_filters = any([company, financial_year, report_title, section, pdf_page is not None])
        search_k = min(total, max(top_k * 8, 64)) if has_filters else min(total, top_k)
        sims = (self._vectors @ q).astype(float)
        top_idx = np.argsort(-sims)[:search_k]

        candidate_ids = [self._id_map[int(i)] for i in top_idx]
        chunks_by_id = self.metadata_store.get_chunks_by_ids(candidate_ids)

        filtered: List[Tuple[Dict[str, Any], float]] = []
        for idx in top_idx:
            chunk = chunks_by_id.get(self._id_map[int(idx)])
            if not chunk:
                continue
            if company and chunk["company"].lower() != company.lower():
                continue
            if financial_year and chunk["financial_year"].lower() != financial_year.lower():
                continue
            if report_title and report_title.lower() not in chunk["report_title"].lower():
                continue
            if section and section.lower() not in chunk["section"].lower():
                continue
            if pdf_page is not None and pdf_page not in chunk.get("pdf_pages", [chunk["pdf_page"]]):
                continue
            filtered.append((chunk, float(sims[int(idx)])))
            if len(filtered) >= top_k:
                break
        return filtered
