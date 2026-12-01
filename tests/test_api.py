"""End-to-end FastAPI endpoint tests (/health, /documents, /query, error handling)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import build_runtime, create_app
from config import Settings
from tests.test_refusal import StubOpenRouterClient
from tests.test_retrieval import DeterministicTestEmbedder


class TestAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.settings = Settings(
            openrouter_api_key="test-key-not-used-by-stub",
            data_directory=root / "reports",
            extracted_directory=root / "extracted",
            processed_directory=root / "processed",
            index_directory=root / "indexes",
            database_path=root / "metadata.db",
        )
        self.runtime = build_runtime(
            settings=self.settings,
            embedder=DeterministicTestEmbedder(),
            llm_client=StubOpenRouterClient(),
        )
        self.app = create_app(runtime=self.runtime)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _seed_three_companies(self) -> None:
        records = [
            (
                "doc_tcs",
                "TCS",
                46,
                "46",
                "Human Capital",
                "TCS reported employee headcount of 607,979 professionals in FY2026.",
            ),
            (
                "doc_infy",
                "Infosys",
                2,
                "3",
                "Corporate Overview",
                "Infosys AI initiatives center on Infosys Topaz and Infosys Topaz Fabric under the AI First Value Framework.",
            ),
            (
                "doc_hcl",
                "HCLTech",
                18,
                "18",
                "Risk Management",
                "HCLTech disclosed major business risks including macroeconomic uncertainty and geopolitical volatility.",
            ),
        ]
        for doc_id, comp, pdf_p, printed_p, sec, text in records:
            self.runtime.metadata_store.upsert_document(
                {
                    "doc_id": doc_id,
                    "file_name": f"{comp.lower()}.pdf",
                    "file_path": str(Path(self.tmp.name) / f"{comp.lower()}.pdf"),
                    "file_hash": f"hash_{comp}",
                    "company": comp,
                    "report_title": "Integrated Annual Report 2025-26",
                    "financial_year": "FY2026",
                    "total_pages": 380,
                    "status": "PROCESSED",
                }
            )
            self.runtime.metadata_store.save_chunks(
                doc_id,
                [
                    {
                        "chunk_id": f"chunk_{comp.lower()}_1",
                        "company": comp,
                        "report_title": "Integrated Annual Report 2025-26",
                        "financial_year": "FY2026",
                        "pdf_page": pdf_p,
                        "pdf_pages": [pdf_p],
                        "printed_page": printed_p,
                        "printed_pages": [printed_p],
                        "section": sec,
                        "chunk_index": 0,
                        "token_count": 30,
                        "chunk_text": text,
                    }
                ],
            )
        self.runtime.vector_store.index_chunks_incremental()

    def test_health_and_missing_index_returns_503(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["index_ready"])
        self.assertTrue(body["openrouter_configured"])
        self.assertIn("vector_backend", body)

        q_resp = self.client.post("/query", json={"question": "What are Infosys AI initiatives?"})
        self.assertEqual(q_resp.status_code, 503)

    def test_documents_and_three_answerable_plus_two_unanswerable_queries(self) -> None:
        self._seed_three_companies()

        docs_resp = self.client.get("/documents")
        self.assertEqual(docs_resp.status_code, 200)
        self.assertEqual(docs_resp.json()["total"], 3)

        answerable = [
            ("What was the employee headcount of TCS in FY2026?", ["TCS"]),
            ("What AI-related initiatives does Infosys discuss in its annual report?", ["Infosys"]),
            ("What are the major business risks disclosed by HCLTech?", ["HCLTech"]),
        ]
        for q, comps in answerable:
            r = self.client.post("/query", json={"question": q, "companies": comps})
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(body["status"], "ANSWERED")
            self.assertGreaterEqual(len(body["citations"]), 1)
            self.assertEqual(body["citations"][0]["company"], comps[0])

        for q in (
            "What will be the revenue of TCS in FY2030?",
            "Which company will have the highest market capitalization in 2030?",
        ):
            r = self.client.post("/query", json={"question": q})
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(body["status"], "NOT_FOUND")
            self.assertIn("NOT FOUND IN THE PROVIDED ANNUAL REPORTS.", body["answer"])
            self.assertEqual(body["citations"], [])

    def test_invalid_question_returns_422(self) -> None:
        self._seed_three_companies()
        r = self.client.post("/query", json={"question": "hi"})
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
