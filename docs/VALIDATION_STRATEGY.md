# Evidence Validation & Hallucination Prevention Strategy

This pipeline treats LLM generation as **untrusted** until verified by deterministic Python checks across five stages:

| Stage | Module | What It Checks | On Failure |
|---|---|---|---|
| **Pre-check** | `rag/query_analyzer.py` | Blocks future predictions (e.g., FY2030 revenue, 2030 market cap), share-price forecasts, investment recommendations, and ambiguous single-company queries. | Immediate `NOT_FOUND` (no LLM call) |
| **Stage 1: Retrieval Relevance** | `validation/evidence_validator.py` | Enforces exact company and financial year metadata match, minimum RRF score, and combined semantic + lexical overlap (never relies on vector similarity alone). | Drops irrelevant chunks |
| **Stage 2: Evidence Sufficiency** | `validation/evidence_validator.py` | For numerical queries (headcount, attrition, revenue, margins), verifies that retrieved chunks contain actual non-year numeric values rather than vague qualitative statements. | `NOT_FOUND` |
| **Stage 3: Company Coverage** | `validation/coverage_validator.py` | Tracks per-company evidence coverage on multi-company comparisons. | Marks missing companies; forces `PARTIALLY_ANSWERED` (or `NOT_FOUND` if zero coverage) |
| **Stage 4: Citation Validation** | `validation/citation_validator.py` | LLM returns only `source_ids` (`chunk_id`). Python resolves every `source_id` against the retrieved chunk pool AND SQLite `MetadataStore` to guarantee company, report title, FY, PDF page, and printed page accuracy. | Rejects invented IDs/pages; triggers retry or `NOT_FOUND` |
| **Stage 5: Claim-Level Support** | `validation/answer_validator.py` | Requires structured JSON with `claims[].source_ids`, verifies significant numbers in each claim appear in its cited chunks, and optionally runs a secondary Gemini claim verifier. | Retries once with expanded `top_k`, then returns `NOT_FOUND` |

## Mandatory Refusal Payload

Whenever verification fails or evidence is absent, `rag/refusal_handler.py` emits:

```text
NOT FOUND IN THE PROVIDED ANNUAL REPORTS.
The requested information could not be verified from the available report evidence. The system will not generate an unsupported answer.
```
