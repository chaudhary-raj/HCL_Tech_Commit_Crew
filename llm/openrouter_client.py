"""OpenRouter API client using the OpenAI-compatible SDK (base_url=https://openrouter.ai/api/v1)."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

from config import Settings

logger = logging.getLogger(__name__)


class OpenRouterClientError(RuntimeError):
    """Raised when OpenRouter API calls fail after retries or when configuration is missing."""


ANSWER_SYSTEM_INSTRUCTION = """You are a strict Annual Report Evidence Analyst.
You MUST answer ONLY from the numbered EVIDENCE CHUNKS provided in the user prompt.

HARD RULES:
1. NEVER use external knowledge, internet knowledge, or model training knowledge.
2. NEVER invent financial numbers, percentages, dates, company names, or page numbers.
3. NEVER infer missing figures for one company from another company's report.
4. NEVER make future predictions or investment recommendations.
5. Every factual claim MUST cite one or more exact chunk_id values from the provided EVIDENCE CHUNKS.
6. If the provided evidence does NOT contain sufficient proof to answer the question, return status "NOT_FOUND".
7. If evidence supports only part of the question (e.g., 2 of 3 companies), return status "PARTIALLY_ANSWERED", answer ONLY the supported parts, and list every unsupported part in "missing_information".
8. Return ONLY valid JSON matching this exact schema:
{
  "status": "ANSWERED" | "PARTIALLY_ANSWERED" | "NOT_FOUND",
  "answer": "Concise, evidence-grounded answer.",
  "claims": [
    {
      "text": "Single verifiable factual claim.",
      "source_ids": ["chunk_xxx"]
    }
  ],
  "missing_information": ["List of missing items if any, otherwise empty list"]
}
Do NOT invent a "citations" array with page numbers — Python code resolves citations deterministically from source_ids.
"""

VERIFIER_SYSTEM_INSTRUCTION = """You are an Evidence Verification Auditor.
Given a question and candidate claims with their cited evidence chunks, determine whether EVERY claim is strictly supported by its cited chunk text without extrapolation or distortion.
Return ONLY valid JSON:
{
  "supported": true | false,
  "unsupported_claims": ["exact claim text if unsupported"],
  "notes": "brief factual reason"
}
"""


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Safely parse a JSON object from LLM output, stripping markdown fences if present."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


class OpenRouterClient:
    """Wrapper around OpenRouter API via the official OpenAI-compatible Python SDK."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_name = settings.openrouter_model
        self.base_url = settings.openrouter_base_url
        self.temperature = settings.temperature
        self.max_retries = max(1, settings.llm_max_retries)
        self.timeout_seconds = settings.llm_timeout_seconds
        self._client = None

    def _get_client(self):
        if not self.settings.openrouter_api_key:
            raise OpenRouterClientError(
                "OPENROUTER_API_KEY is not configured. Set it in your .env file before querying."
            )
        if self._client is None:
            try:
                from openai import OpenAI  # type: ignore
            except ImportError as exc:
                raise OpenRouterClientError(
                    "The `openai` Python SDK is required for the OpenRouter API. Run: pip install openai"
                ) from exc

            self._client = OpenAI(
                api_key=self.settings.openrouter_api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
            )
        return self._client

    def _generate_json(self, system_instruction: str, user_prompt: str) -> Dict[str, Any]:
        client = self._get_client()
        last_exc: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model_name,
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content = response.choices[0].message.content if response.choices else ""
                if not content or not content.strip():
                    raise OpenRouterClientError("OpenRouter API returned an empty response.")
                return _extract_json_object(content)
            except Exception as exc:
                last_exc = exc
                err_msg = str(exc)
                if self.settings.openrouter_api_key:
                    err_msg = err_msg.replace(self.settings.openrouter_api_key, "[REDACTED]")
                is_retryable = any(
                    marker in err_msg.lower()
                    for marker in ("429", "rate", "quota", "timeout", "503", "500", "unavailable")
                )
                logger.warning(
                    "OpenRouter API attempt %d/%d failed: %s", attempt, self.max_retries, err_msg
                )
                if attempt < self.max_retries and is_retryable:
                    sleep_sec = min(16.0, 2.0 ** (attempt - 1))
                    time.sleep(sleep_sec)
                    continue
                break

        raise OpenRouterClientError(f"OpenRouter generation failed after {self.max_retries} attempt(s): {last_exc}")

    def generate_grounded_answer(
        self,
        question: str,
        evidence_chunks: List[Dict[str, Any]],
        missing_companies: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Generate structured JSON answer strictly from the supplied evidence chunks."""
        context_blocks: List[str] = []
        for ch in evidence_chunks:
            printed = ch.get("printed_page") or "N/A"
            context_blocks.append(
                f"[SOURCE_ID: {ch['chunk_id']}]\n"
                f"Company: {ch['company']} | Report: {ch['report_title']} | "
                f"FY: {ch['financial_year']} | PDF Page: {ch['pdf_page']} | Printed Page: {printed} | "
                f"Section: {ch.get('section', 'General')}\n"
                f"Text:\n{ch['chunk_text']}\n"
            )

        missing_note = ""
        if missing_companies:
            missing_note = (
                "\nNOTE: No verified evidence was retrieved for the following requested companies: "
                f"{', '.join(missing_companies)}. Do NOT fabricate answers for them; "
                "set status to PARTIALLY_ANSWERED and list them in missing_information.\n"
            )

        prompt = (
            f"USER QUESTION:\n{question}\n"
            f"{missing_note}\n"
            f"EVIDENCE CHUNKS:\n" + "\n---\n".join(context_blocks)
        )
        return self._generate_json(ANSWER_SYSTEM_INSTRUCTION, prompt)

    def verify_claims(
        self,
        question: str,
        claims: List[Dict[str, Any]],
        chunks_by_id: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Optional secondary OpenRouter check verifying that cited chunks support each claim."""
        items: List[str] = []
        for idx, claim in enumerate(claims, start=1):
            src_texts = []
            for sid in claim.get("source_ids", []):
                ch = chunks_by_id.get(sid)
                if ch:
                    src_texts.append(f"[{sid} | {ch['company']} p.{ch['pdf_page']}]: {ch['chunk_text']}")
            items.append(
                f"Claim {idx}: {claim.get('text', '')}\nCited Evidence:\n" + "\n".join(src_texts)
            )
        prompt = f"QUESTION: {question}\n\n" + "\n\n".join(items)
        return self._generate_json(VERIFIER_SYSTEM_INSTRUCTION, prompt)
