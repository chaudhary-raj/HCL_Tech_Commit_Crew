"""Tests for vector retrieval, BM25 keyword retrieval, RRF fusion, and per-company isolation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import List

import numpy as np

from rag.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from rag.keyword_retriever import KeywordRetriever
from rag.vector_retriever import VectorRetriever
from rag.vector_store import VectorStore
from storage.metadata_store import MetadataStore


class DeterministicTestEmbedder:
    """Fast bag-of-words hash embedder for deterministic offline retrieval tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in text.lower().split():
            idx = hash(token.strip(".,?!%()")) % self.dim
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class TestRetrieval(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.store = MetadataStore(root / "metadata.db")
        self.embedder = DeterministicTestEmbedder()
        self.vstore = VectorStore(root / "indexes", self.store, self.embedder)

        docs = [
            ("doc_tcs", "TCS", "Integrated Annual Report 2025-26", "FY2026"),
            ("doc_infy", "Infosys", "Integrated Annual Report 2025-26", "FY2026"),
            ("doc_hcl", "HCLTech", "Integrated Annual Report 2025-26", "FY2026"),
        ]
        for doc_id, comp, title, fy in docs:
            self.store.upsert_document(
                {
                    "doc_id": doc_id,
                    "file_name": f"{comp.lower()}.pdf",
                    "file_path": str(root / f"{comp.lower()}.pdf"),
                    "file_hash": f"hash_{comp}",
                    "company": comp,
                    "report_title": title,
                    "financial_year": fy,
                    "total_pages": 100,
                    "status": "PROCESSED",
                }
            )

        self.store.save_chunks(
            "doc_tcs",
            [
                {
                    "chunk_id": "chunk_tcs_1",
                    "company": "TCS",
                    "report_title": "Integrated Annual Report 2025-26",
                    "financial_year": "FY2026",
                    "pdf_page": 46,
                    "pdf_pages": [46],
                    "printed_page": "46",
                    "printed_pages": ["46"],
                    "section": "Human Capital",
                    "chunk_index": 0,
                    "token_count": 30,
                    "chunk_text": "TCS total employee headcount was 607,979 in FY2026.",
                }
            ],
        )
        self.store.save_chunks(
            "doc_infy",
            [
                {
                    "chunk_id": "chunk_infy_1",
                    "company": "Infosys",
                    "report_title": "Integrated Annual Report 2025-26",
                    "financial_year": "FY2026",
                    "pdf_page": 2,
                    "pdf_pages": [2],
                    "printed_page": "3",
                    "printed_pages": ["3"],
                    "section": "Corporate Overview",
                    "chunk_index": 0,
                    "token_count": 35,
                    "chunk_text": "Infosys AI First Value Framework is powered by Infosys Topaz and Infosys Topaz Fabric.",
                }
            ],
        )
        self.store.save_chunks(
            "doc_hcl",
            [
                {
                    "chunk_id": "chunk_hcl_1",
                    "company": "HCLTech",
                    "report_title": "Integrated Annual Report 2025-26",
                    "financial_year": "FY2026",
                    "pdf_page": 18,
                    "pdf_pages": [18],
                    "printed_page": "18",
                    "printed_pages": ["18"],
                    "section": "Risk Management",
                    "chunk_index": 0,
                    "token_count": 35,
                    "chunk_text": "HCLTech disclosed macroeconomic uncertainty, geopolitical volatility, and cautious tech spending as major risks.",
                }
            ],
        )
        self.vstore.index_chunks_incremental()

        self.hybrid = HybridRetriever(
            vector_retriever=VectorRetriever(self.vstore, self.embedder),
            keyword_retriever=KeywordRetriever(self.store),
            rrf_k=60,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_incremental_indexing_skips_already_indexed(self) -> None:
        second_run = self.vstore.index_chunks_incremental()
        self.assertEqual(second_run["indexed_new"], 0)
        self.assertEqual(second_run["total_vectors"], 3)

    def test_hybrid_company_isolation(self) -> None:
        res = self.hybrid.retrieve(
            query="AI initiatives and Topaz",
            companies=["Infosys", "TCS"],
            financial_year="FY2026",
        )
        self.assertIn("Infosys", res)
        self.assertIn("TCS", res)
        for ch in res["Infosys"]:
            self.assertEqual(ch.company, "Infosys")
        for ch in res["TCS"]:
            self.assertEqual(ch.company, "TCS")

    def test_rrf_deduplicates_and_combines_scores(self) -> None:
        vec_hits = self.hybrid.vector_retriever.retrieve("Infosys Topaz AI", company="Infosys")
        bm25_hits = self.hybrid.keyword_retriever.retrieve("Infosys Topaz AI", company="Infosys")
        fused = reciprocal_rank_fusion(vec_hits, bm25_hits, rrf_k=60)
        self.assertEqual(len(fused), 1)
        self.assertAlmostEqual(fused[0].rrf_score, (1.0 / 61.0) + (1.0 / 61.0), places=6)


if __name__ == "__main__":
    unittest.main()
