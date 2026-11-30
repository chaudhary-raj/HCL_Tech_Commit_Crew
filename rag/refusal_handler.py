"""Strict refusal handler enforcing verified NOT_FOUND and PARTIALLY_ANSWERED responses."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

STANDARD_REFUSAL_TEXT = (
    "NOT FOUND IN THE PROVIDED ANNUAL REPORTS.\n"
    "The requested information could not be verified from the available report evidence. "
    "The system will not generate an unsupported answer."
)


class RefusalHandler:
    """Produces deterministic refusal and partial-answer payloads without hallucinations."""

    @staticmethod
    def build_not_found(
        reason: Optional[str] = None,
        missing_information: Optional[List[str]] = None,
        retrieval_debug: Optional[List[Dict[str, Any]]] = None,
        validation_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        missing = list(missing_information or [])
        if reason and reason not in missing:
            missing.append(reason)
        return {
            "status": "NOT_FOUND",
            "answer": STANDARD_REFUSAL_TEXT,
            "claims": [],
            "citations": [],
            "missing_information": missing,
            "retrieval_debug": retrieval_debug or [],
            "validation_summary": validation_summary or {"passed": False, "reason": reason or "Insufficient evidence"},
        }

    @staticmethod
    def build_clarification_needed(
        clarification_message: str,
    ) -> Dict[str, Any]:
        return {
            "status": "NOT_FOUND",
            "answer": f"{STANDARD_REFUSAL_TEXT}\n\nClarification needed: {clarification_message}",
            "claims": [],
            "citations": [],
            "missing_information": [clarification_message],
            "retrieval_debug": [],
            "validation_summary": {"passed": False, "reason": "Ambiguous company reference"},
        }
