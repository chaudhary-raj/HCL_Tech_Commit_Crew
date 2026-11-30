"""Automated RAG evaluation harness computing Recall@K, citation, refusal, and latency metrics."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import build_runtime


def evaluate_dataset(questions_path: Path, output_path: Path) -> Dict[str, Any]:
    runtime = build_runtime()
    data = json.loads(questions_path.read_text(encoding="utf-8"))
    questions: List[Dict[str, Any]] = data.get("questions", [])

    results: List[Dict[str, Any]] = []
    latencies: List[float] = []

    answerable_total = 0
    answerable_correct = 0
    unanswerable_total = 0
    correct_refusals = 0
    unsupported_answers = 0

    recall_hits = 0
    recall_eligible = 0
    citation_valid_count = 0
    citation_total = 0
    coverage_passed = 0
    coverage_eligible = 0

    for item in questions:
        t0 = time.perf_counter()
        resp = runtime.answer_generator.answer_question(
            question=item["question"],
            companies=item.get("companies") or None,
            financial_year=item.get("financial_year"),
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        latencies.append(latency_ms)

        expected_status = item["expected_status"]
        actual_status = resp["status"]
        answer_lower = resp.get("answer", "").lower()
        citations = resp.get("citations") or []
        debug_chunks = resp.get("retrieval_debug") or []

        # Retrieval Recall@K (keyword or verified PDF page hit in retrieved chunks)
        exp_keywords = [kw.lower() for kw in item.get("expected_keywords", [])]
        exp_pages = set(item.get("verified_pdf_pages", []))
        if exp_keywords or exp_pages:
            recall_eligible += 1
            retrieved_text = " ".join(ch.get("excerpt", "").lower() for ch in debug_chunks)
            retrieved_pages = {ch.get("pdf_page") for ch in debug_chunks}
            kw_hit = any(kw in retrieved_text for kw in exp_keywords) if exp_keywords else False
            page_hit = bool(exp_pages & retrieved_pages) if exp_pages else False
            if kw_hit or page_hit:
                recall_hits += 1

        # Citation correctness: every returned citation must exist in MetadataStore with matching page
        for cit in citations:
            citation_total += 1
            db_chunk = runtime.metadata_store.get_chunk(cit["chunk_id"])
            if (
                db_chunk is not None
                and db_chunk["company"] == cit["company"]
                and int(db_chunk["pdf_page"]) == int(cit["pdf_page"])
            ):
                citation_valid_count += 1

        # Evidence coverage on requested companies
        req_companies = item.get("companies") or []
        if expected_status == "ANSWERED" and req_companies:
            coverage_eligible += 1
            cited_companies = {c["company"].lower() for c in citations}
            if all(rc.lower() in cited_companies for rc in req_companies):
                coverage_passed += 1

        # Answer / refusal accuracy
        if expected_status == "NOT_FOUND":
            unanswerable_total += 1
            if actual_status == "NOT_FOUND":
                correct_refusals += 1
            else:
                unsupported_answers += 1
        else:
            answerable_total += 1
            kw_ok = (
                any(kw in answer_lower for kw in exp_keywords)
                if exp_keywords
                else True
            )
            if actual_status in {"ANSWERED", "PARTIALLY_ANSWERED"} and citations and kw_ok:
                answerable_correct += 1

        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_status": expected_status,
                "actual_status": actual_status,
                "citation_count": len(citations),
                "latency_ms": latency_ms,
                "missing_information": resp.get("missing_information", []),
            }
        )

    metrics = {
        "total_questions": len(questions),
        "retrieval_recall_at_k": round(recall_hits / recall_eligible, 4) if recall_eligible else None,
        "citation_correctness": round(citation_valid_count / citation_total, 4) if citation_total else None,
        "answer_correctness": round(answerable_correct / answerable_total, 4) if answerable_total else None,
        "evidence_coverage": round(coverage_passed / coverage_eligible, 4) if coverage_eligible else None,
        "unsupported_answer_rate": round(unsupported_answers / unanswerable_total, 4) if unanswerable_total else None,
        "correct_refusal_rate": round(correct_refusals / unanswerable_total, 4) if unanswerable_total else None,
        "average_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }

    report = {"metrics": metrics, "per_question_results": results}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run R2 Annual Report RAG evaluation suite.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "evaluation_questions.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "evaluation_report.json",
    )
    args = parser.parse_args()
    report = evaluate_dataset(args.questions, args.output)
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
