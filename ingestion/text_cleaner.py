"""Text cleaning utilities that preserve financial figures, headings, and tables."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import List, Set

from ingestion.document_metadata import ExtractedPage

# Lines that look purely like numeric metrics/currency should NEVER be stripped as headers/footers
_FINANCIAL_LINE_RE = re.compile(r"([₹$€£]|%|crore|million|billion|\b\d{1,3}(?:,\d{2,3})+\b)", re.IGNORECASE)


def normalize_unicode(text: str) -> str:
    """Normalize unicode while preserving currency symbols, dashes, and financial notation."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    # Repair hyphenated line breaks across wrapped words (e.g., "trans-\nformation")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    return text


def detect_repeated_headers_footers(pages: List[ExtractedPage], min_ratio: float = 0.25) -> Set[str]:
    """Identify repeated running headers/footers occurring across many pages."""
    if len(pages) < 5:
        return set()
    edge_counter: Counter[str] = Counter()
    for page in pages:
        lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
        if not lines:
            continue
        edges = set(lines[:2] + lines[-2:])
        for line in edges:
            # Strip standalone trailing/leading page numbers for frequency grouping
            normalized = re.sub(r"^\d{1,4}\s+|\s+\d{1,4}$", "", line).strip()
            if 5 <= len(normalized) <= 90 and not _FINANCIAL_LINE_RE.search(normalized):
                edge_counter[normalized] += 1

    threshold = max(3, int(len(pages) * min_ratio))
    return {line for line, count in edge_counter.items() if count >= threshold}


def clean_page_text(text: str, repeated_edges: Set[str] | None = None) -> str:
    """Clean extracted page text without removing numbers, units, headings, or tables."""
    if not text:
        return ""
    text = normalize_unicode(text)
    repeated_edges = repeated_edges or set()

    cleaned_lines: List[str] = []
    in_table = False

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped == "[TABLE]":
            in_table = True
            cleaned_lines.append(stripped)
            continue
        if stripped == "[/TABLE]":
            in_table = False
            cleaned_lines.append(stripped)
            continue

        if in_table:
            # Preserve table rows verbatim (normalize only internal runs of spaces)
            cleaned_lines.append(re.sub(r"[ \t]{2,}", " ", stripped))
            continue

        if not stripped:
            cleaned_lines.append("")
            continue

        # Remove isolated page-number-only lines that are artifacts (not financial tables)
        if re.fullmatch(r"Page\s+\d+\s*(?:of\s+\d+)?", stripped, re.IGNORECASE):
            continue

        # Remove safely detected running headers/footers
        edge_key = re.sub(r"^\d{1,4}\s+|\s+\d{1,4}$", "", stripped).strip()
        if edge_key in repeated_edges:
            continue

        # Collapse excessive horizontal whitespace while preserving tokens & numbers
        cleaned_lines.append(re.sub(r"[ \t]{2,}", " ", stripped))

    joined = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines to 2 (preserve paragraph boundaries)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def clean_document_pages(pages: List[ExtractedPage]) -> List[ExtractedPage]:
    """Clean all pages in a document using cross-page header/footer detection."""
    repeated_edges = detect_repeated_headers_footers(pages)
    cleaned: List[ExtractedPage] = []
    for page in pages:
        cleaned_text = clean_page_text(page.text, repeated_edges=repeated_edges)
        cleaned.append(
            ExtractedPage(
                doc_id=page.doc_id,
                company=page.company,
                report_title=page.report_title,
                financial_year=page.financial_year,
                pdf_page=page.pdf_page,
                printed_page=page.printed_page,
                section=page.section,
                text=cleaned_text,
                char_count=len(cleaned_text),
                has_tables=page.has_tables,
                extraction_status=page.extraction_status,
                error_message=page.error_message,
            )
        )
    return cleaned
