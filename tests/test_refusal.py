"""Tests for strict refusal handling, unsupported predictions, and missing OpenRouter API key errors."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import Settings
from llm.openrouter_client import OpenRouterClient, OpenRouterClientError
from rag.answer_generator import AnswerGenerator
from rag.hybrid_retriever import HybridRetriever
from rag.keyword_retriever import KeywordRetriever
from rag.refusal_handler import STANDARD_REFUSAL_TEXT
from rag.vector_retriever import VectorRetriever
from rag.vector_store import VectorStore
from storage.metadata_store import MetadataStore
from tests.test_retrieval import DeterministicTestEmbedder


class StubOpenRouterClient:
    """Deterministic stub for offline end-to-end refusal and answer pipeline tests."""

    def __init__(self, fail_with_error: bool = False) -> None:
        self.fail_with_error = fail_with_error

    def generate_grounded_answer(
        self,
        question: str,
        evidence_chunks: List[Dict[str, Any]],
        missing_companies: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if self.fail_with_error:
            raise OpenRouterClientError("Simulated OpenRouter API 429 rate limit failure")
        if not evidence_chunks:
            return {"status": "NOT_FOUND", "answer": "", "claims": [], "missing_information": []}
        first = evidence_chunks[0]
        return {
            "status": "PARTIALLY_ANSWERED" if missing_companies else "ANSWERED",
            "answer": first["chunk_text"],
            "claims": [{"text": first["chunk_text"], "source_ids": [first["chunk_id"]]}],
            "missing_information": [],
        }


class TestRefusal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.settings = Settings(
            openrouter_api_key="",
            data_directory=root / "reports",
            extracted_directory=root / "extracted",
            processed_directory=root / "processed",
            index_directory=root / "indexes",
            database_path=root / "metadata.db",
        )
        self.store = MetadataStore(self.settings.database_path)
        self.embedder = DeterministicTestEmbedder()
        self.vstore = VectorStore(self.settings.index_directory, self.store, self.embedder)

        self.store.upsert_document(
            {
                "doc_id": "doc_tcs",
                "file_name": "tcs.pdf",
                "file_path": str(root / "tcs.pdf"),
                "file_hash": "hash_tcs",
                "company": "TCS",
                "report_title": "Integrated Annual Report 2025-26",
                "financial_year": "FY2026",
                "total_pages": 383,
                "status": "PROCESSED",
            }
        )
        self.store.save_chunks(
            "doc_tcs",
            [
                {
                    "chunk_id": "chunk_tcs_hc",
                    "company": "TCS",
                    "report_title": "Integrated Annual Report 2025-26",
                    "financial_year": "FY2026",
                    "pdf_page": 46,
                    "pdf_pages": [46],
                    "printed_page": "46",
                    "printed_pages": ["46"],
                    "section": "Human Capital",
                    "chunk_index": 0,
                    "token_count": 20,
                    "chunk_text": "TCS reported an employee headcount of 607,979 in FY2026.",
                }
            ],
        )
        self.vstore.index_chunks_incremental()

        self.hybrid = HybridRetriever(
            vector_retriever=VectorRetriever(self.vstore, self.embedder),
            keyword_retriever=KeywordRetriever(self.store),
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_unanswerable_future_predictions_refused(self) -> None:
        gen = AnswerGenerator(self.settings, self.store, self.hybrid, StubOpenRouterClient())

        r1 = gen.answer_question("What will be the revenue of TCS in FY2030?")
        self.assertEqual(r1["status"], "NOT_FOUND")
        self.assertEqual(r1["answer"], STANDARD_REFUSAL_TEXT)
        self.assertEqual(r1["citations"], [])

        r2 = gen.answer_question("Which company will have the highest market capitalization in 2030?")
        self.assertEqual(r2["status"], "NOT_FOUND")
        self.assertEqual(r2["answer"], STANDARD_REFUSAL_TEXT)

    def test_missing_api_key_raises_clean_error(self) -> None:
        client = OpenRouterClient(self.settings)
        with self.assertRaises(OpenRouterClientError):
            client.generate_grounded_answer("Test?", [])

    def test_api_failure_propagates_cleanly(self) -> None:
        gen = AnswerGenerator(self.settings, self.store, self.hybrid, StubOpenRouterClient(fail_with_error=True))
        with self.assertRaises(OpenRouterClientError):
            gen.answer_question("What was the employee headcount of TCS in FY2026?")


if __name__ == "__main__":
    unittest.main()
