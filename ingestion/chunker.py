"""Paragraph-aware, section-aware, and table-preserving chunking pipeline."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import List, Optional

from ingestion.document_metadata import DocumentChunk, ExtractedPage


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token count approximation (~1.3 tokens per word)."""
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.3))


@dataclass
class _AtomicUnit:
    """A paragraph or intact table block bound to its exact page and section metadata."""

    text: str
    pdf_page: int
    printed_page: Optional[str]
    section: str
    is_table: bool = False
    tokens: int = 0


def _split_page_into_units(page: ExtractedPage) -> List[_AtomicUnit]:
    """Split a page into paragraphs while keeping [TABLE]...[/TABLE] blocks intact with headings."""
    if not page.text.strip():
        return []

    units: List[_AtomicUnit] = []
    parts = re.split(r"(\[TABLE\].*?\[/TABLE\])", page.text, flags=re.DOTALL)
    pending_heading: Optional[str] = None

    for part in parts:
        block = part.strip()
        if not block:
            continue
        if block.startswith("[TABLE]") and block.endswith("[/TABLE]"):
            table_text = f"{pending_heading}\n{block}" if pending_heading else block
            pending_heading = None
            units.append(
                _AtomicUnit(
                    text=table_text,
                    pdf_page=page.pdf_page,
                    printed_page=page.printed_page,
                    section=page.section,
                    is_table=True,
                    tokens=estimate_tokens(table_text),
                )
            )
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", block) if p.strip()]
        for idx, para in enumerate(paragraphs):
            # If the last short paragraph immediately precedes a table, attach it as table heading
            is_last = idx == len(paragraphs) - 1
            if is_last and len(para) <= 140 and not para.endswith("."):
                pending_heading = para
                continue
            units.append(
                _AtomicUnit(
                    text=para,
                    pdf_page=page.pdf_page,
                    printed_page=page.printed_page,
                    section=page.section,
                    is_table=False,
                    tokens=estimate_tokens(para),
                )
            )

    if pending_heading:
        units.append(
            _AtomicUnit(
                text=pending_heading,
                pdf_page=page.pdf_page,
                printed_page=page.printed_page,
                section=page.section,
                is_table=False,
                tokens=estimate_tokens(pending_heading),
            )
        )
    return units


def _split_oversized_unit(unit: _AtomicUnit, max_tokens: int) -> List[_AtomicUnit]:
    """Split a very long prose paragraph by sentences while preserving metadata."""
    if unit.is_table or unit.tokens <= max_tokens:
        return [unit]

    sentences = re.split(r"(?<=[.!?])\s+", unit.text)
    sub_units: List[_AtomicUnit] = []
    buf: List[str] = []
    buf_tokens = 0

    for sent in sentences:
        sent_tokens = estimate_tokens(sent)
        if buf and buf_tokens + sent_tokens > max_tokens:
            joined = " ".join(buf)
            sub_units.append(
                _AtomicUnit(
                    text=joined,
                    pdf_page=unit.pdf_page,
                    printed_page=unit.printed_page,
                    section=unit.section,
                    is_table=False,
                    tokens=estimate_tokens(joined),
                )
            )
            buf = [sent]
            buf_tokens = sent_tokens
        else:
            buf.append(sent)
            buf_tokens += sent_tokens

    if buf:
        joined = " ".join(buf)
        sub_units.append(
            _AtomicUnit(
                text=joined,
                pdf_page=unit.pdf_page,
                printed_page=unit.printed_page,
                section=unit.section,
                is_table=False,
                tokens=estimate_tokens(joined),
            )
        )
    return sub_units


class AnnualReportChunker:
    """Builds metadata-rich chunks with configurable size, overlap, and multi-page support."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_pages(self, pages: List[ExtractedPage]) -> List[DocumentChunk]:
        """Convert cleaned ExtractedPage objects into DocumentChunk objects."""
        if not pages:
            return []

        units: List[_AtomicUnit] = []
        for page in pages:
            if page.extraction_status == "FAILED" or not page.text.strip():
                continue
            for unit in _split_page_into_units(page):
                units.extend(_split_oversized_unit(unit, self.chunk_size))

        if not units:
            return []

        ref = pages[0]
        chunks: List[DocumentChunk] = []
        current_units: List[_AtomicUnit] = []
        current_tokens = 0
        chunk_index = 0

        def flush_chunk(selected: List[_AtomicUnit], idx: int) -> DocumentChunk:
            section = selected[0].section
            pdf_pages = sorted({u.pdf_page for u in selected})
            printed_pages = []
            for u in selected:
                if u.printed_page and u.printed_page not in printed_pages:
                    printed_pages.append(u.printed_page)
            has_table = any(u.is_table for u in selected)

            body = "\n\n".join(u.text for u in selected)
            if section and not body.lower().startswith(section.lower()):
                chunk_text = f"Section: {section}\n{body}"
            else:
                chunk_text = body

            raw_id = f"{ref.doc_id}:{idx}:{pdf_pages[0]}:{hashlib.md5(chunk_text.encode('utf-8')).hexdigest()[:8]}"
            chunk_id = f"chunk_{hashlib.sha1(raw_id.encode('utf-8')).hexdigest()[:12]}"

            return DocumentChunk(
                chunk_id=chunk_id,
                doc_id=ref.doc_id,
                company=ref.company,
                report_title=ref.report_title,
                financial_year=ref.financial_year,
                pdf_page=pdf_pages[0],
                pdf_pages=pdf_pages,
                printed_page=printed_pages[0] if printed_pages else None,
                printed_pages=printed_pages,
                section=section,
                chunk_index=idx,
                token_count=estimate_tokens(chunk_text),
                has_table=has_table,
                chunk_text=chunk_text,
            )

        for unit in units:
            section_changed = bool(current_units) and (unit.section != current_units[-1].section)
            exceeds_budget = bool(current_units) and (current_tokens + unit.tokens > self.chunk_size)

            if section_changed or exceeds_budget:
                chunks.append(flush_chunk(current_units, chunk_index))
                chunk_index += 1

                if section_changed:
                    # Start fresh on a new section heading
                    current_units = [unit]
                    current_tokens = unit.tokens
                else:
                    # Carry trailing overlap units within the same section
                    overlap_units: List[_AtomicUnit] = []
                    overlap_tokens = 0
                    for prev in reversed(current_units):
                        if prev.is_table:
                            break
                        if overlap_tokens + prev.tokens <= self.chunk_overlap:
                            overlap_units.insert(0, prev)
                            overlap_tokens += prev.tokens
                        else:
                            break
                    current_units = overlap_units + [unit]
                    current_tokens = overlap_tokens + unit.tokens
            else:
                current_units.append(unit)
                current_tokens += unit.tokens

        if current_units:
            chunks.append(flush_chunk(current_units, chunk_index))

        return chunks
