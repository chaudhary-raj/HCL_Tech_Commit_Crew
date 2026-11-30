"""Document metadata schemas and dynamic metadata inference (no hardcoded company lists)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DocumentMetadata:
    """Canonical source-register metadata for an ingested annual report."""

    doc_id: str
    file_name: str
    file_path: str
    file_hash: str
    file_size_bytes: int
    company: str
    report_title: str
    financial_year: str
    total_pages: int = 0
    machine_readable: bool = True
    ocr_required: bool = False
    low_text_pages: int = 0
    failed_pages: int = 0
    status: str = "PENDING"
    error_message: Optional[str] = None
    source_type: str = "local"
    source_uri: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "file_name": self.file_name,
            "file_path": self.file_path,
            "file_hash": self.file_hash,
            "file_size_bytes": self.file_size_bytes,
            "company": self.company,
            "report_title": self.report_title,
            "financial_year": self.financial_year,
            "total_pages": self.total_pages,
            "machine_readable": self.machine_readable,
            "ocr_required": self.ocr_required,
            "low_text_pages": self.low_text_pages,
            "failed_pages": self.failed_pages,
            "status": self.status,
            "error_message": self.error_message,
            "source_type": self.source_type,
            "source_uri": self.source_uri,
        }


@dataclass
class ExtractedPage:
    """Structured page object preserving both PDF page index and printed page number."""

    doc_id: str
    company: str
    report_title: str
    financial_year: str
    pdf_page: int
    printed_page: Optional[str]
    section: str
    text: str
    char_count: int = 0
    has_tables: bool = False
    extraction_status: str = "OK"
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "company": self.company,
            "report_title": self.report_title,
            "financial_year": self.financial_year,
            "pdf_page": self.pdf_page,
            "printed_page": self.printed_page,
            "section": self.section,
            "text": self.text,
            "char_count": self.char_count,
            "has_tables": self.has_tables,
            "extraction_status": self.extraction_status,
            "error_message": self.error_message,
        }


@dataclass
class DocumentChunk:
    """Chunk with complete source lineage, including multi-page spans."""

    chunk_id: str
    doc_id: str
    company: str
    report_title: str
    financial_year: str
    pdf_page: int
    pdf_pages: List[int] = field(default_factory=list)
    printed_page: Optional[str] = None
    printed_pages: List[str] = field(default_factory=list)
    section: str = "General"
    chunk_index: int = 0
    token_count: int = 0
    has_table: bool = False
    chunk_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "company": self.company,
            "report_title": self.report_title,
            "financial_year": self.financial_year,
            "pdf_page": self.pdf_page,
            "pdf_pages": self.pdf_pages or [self.pdf_page],
            "printed_page": self.printed_page,
            "printed_pages": self.printed_pages,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "token_count": self.token_count,
            "has_table": self.has_table,
            "chunk_text": self.chunk_text,
        }


def compute_file_hash(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hash of a file for deterministic deduplication."""
    sha = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            sha.update(buf)
    return sha.hexdigest()


def load_metadata_overrides(reports_dir: Path) -> Dict[str, Dict[str, str]]:
    """Load optional manual metadata overrides from data/reports/metadata_overrides.json."""
    override_path = reports_dir / "metadata_overrides.json"
    if not override_path.exists():
        return {}
    try:
        data = json.loads(override_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


_FY_SPAN_RE = re.compile(r"\b(20\d{2})\s*[-–/]\s*(\d{2,4})\b")
_FY_SHORT_RE = re.compile(r"\bFY\s*['’]?(20\d{2}|\d{2})\b", re.IGNORECASE)
_ANNUAL_REPORT_TITLE_RE = re.compile(
    r"((?:Integrated\s+)?Annual\s+Report\s*(?:20\d{2}\s*[-–/]\s*\d{2,4}|FY\s*\d{2,4})?)",
    re.IGNORECASE,
)


def infer_financial_year(sample_text: str, file_name: str) -> str:
    """Infer standardized financial year (e.g., FY2026) from document text or filename."""
    for source in (sample_text[:8000], file_name):
        span = _FY_SPAN_RE.search(source)
        if span:
            start_yr = int(span.group(1))
            end_part = span.group(2)
            end_yr = int(end_part) if len(end_part) == 4 else (start_yr // 100) * 100 + int(end_part)
            if end_yr == start_yr + 1:
                return f"FY{end_yr}"
        short = _FY_SHORT_RE.search(source)
        if short:
            yr = short.group(1)
            full_yr = f"20{yr}" if len(yr) == 2 else yr
            return f"FY{full_yr}"
    return "UNKNOWN_FY"


def infer_report_title(sample_text: str, file_name: str, financial_year: str) -> str:
    """Infer annual report title from opening pages or filename."""
    match = _ANNUAL_REPORT_TITLE_RE.search(sample_text[:5000])
    if match:
        title = re.sub(r"\s+", " ", match.group(1)).strip()
        if len(title) >= 13:
            return title
    stem = Path(file_name).stem.replace("_", " ").replace("-", " ")
    stem = re.sub(r"\s+", " ", stem).strip().title()
    if financial_year != "UNKNOWN_FY" and financial_year not in stem:
        return f"{stem} ({financial_year})"
    return stem or "Annual Report"


def infer_company_name(sample_text: str, file_name: str, pdf_metadata: Optional[Dict[str, Any]] = None) -> str:
    """Dynamically infer company name from PDF metadata, opening text, or filename."""
    # 1. Check for explicit "<Company> Integrated Annual Report" or "<Company> Annual Report" in opening pages
    header_match = re.search(
        r"\b([A-Z][A-Za-z0-9&.\- ]{1,35}?)\s+(?:Integrated\s+)?Annual\s+Report\b",
        sample_text[:4000],
    )
    if header_match:
        candidate = re.sub(r"\s+", " ", header_match.group(1)).strip(" -–:|'")
        # Filter out generic words that aren't company names
        generic = {"the", "this", "our", "integrated", "digital", "copy", "of", "view", "read"}
        words = [w for w in candidate.split() if w.lower() not in generic]
        if words and 1 <= len(words) <= 4:
            cleaned = " ".join(words)
            if len(cleaned) >= 2:
                return cleaned

    # 2. Check PDF author/title metadata if present
    if pdf_metadata:
        for key in ("author", "title", "subject"):
            val = str(pdf_metadata.get(key) or "").strip()
            if val and len(val) <= 40 and "adobe" not in val.lower() and "acrobat" not in val.lower():
                cleaned = re.sub(r"(?i)(integrated\s+)?annual\s+report.*$", "", val).strip(" -–:|")
                if len(cleaned) >= 2:
                    return cleaned

    # 3. Fallback to cleaned filename stem
    stem = Path(file_name).stem
    stem = re.sub(r"(?i)(integrated|annual|report|fy\d{2,4}|20\d{2}[-_]?\d{0,4})", " ", stem)
    stem = re.sub(r"[_\-]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip()
    if stem:
        # Preserve acronyms (<=4 letters) in uppercase, otherwise title-case
        return stem.upper() if len(stem) <= 4 else stem.title()
    return "Unknown Company"


def detect_printed_page_number(page_text: str, pdf_page: int) -> Optional[str]:
    """Detect printed page number from header or footer lines, separate from PDF page index."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    if not lines:
        return None
    candidates = lines[:3] + lines[-3:]
    for line in candidates:
        # Exact standalone number (e.g., "43" or "05")
        if re.fullmatch(r"\d{1,4}", line):
            num = int(line)
            if 1 <= num <= 1500 and abs(num - pdf_page) <= 100:
                return str(num)
        # Running header/footer ending with page number (e.g., "Integrated Annual Report 2025-26  43")
        tail = re.search(r"(?:Annual\s+Report\s+20\d{2}[-–]\d{2}|Page)\s+(\d{1,4})\b", line, re.IGNORECASE)
        if tail:
            num = int(tail.group(1))
            if 1 <= num <= 1500:
                return str(num)
    return None


_KNOWN_SECTION_PATTERNS = [
    r"Management Discussion and Analysis",
    r"Board['’]?s Report",
    r"Directors['’]? Report",
    r"Corporate Governance Report",
    r"Business Responsibility and Sustainability Report",
    r"Independent Auditor['’]?s Report",
    r"Consolidated Financial Statements",
    r"Standalone Financial Statements",
    r"Notes forming part of the .*?Financial Statements",
    r"Risk Management",
    r"Human Capital",
    r"Intellectual Capital",
    r"Financial Capital",
    r"Natural Capital",
    r"Social (?:and Relationship )?Capital",
    r"Message from the (?:Chairperson|Chairman|CEO)",
    r"Letter from the (?:Chairman|CEO)",
    r"Corporate Overview",
    r"Statutory Reports?",
]
_SECTION_RE = re.compile("|".join(_KNOWN_SECTION_PATTERNS), re.IGNORECASE)


def detect_section_heading(page_text: str, previous_section: str = "General") -> str:
    """Detect section heading from top of page; carry forward previous section when absent."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    top_window = "\n".join(lines[:12])
    match = _SECTION_RE.search(top_window)
    if match:
        return re.sub(r"\s+", " ", match.group(0)).strip()

    # Heuristic: short title-like heading on first few lines
    for line in lines[:5]:
        if 4 <= len(line) <= 70 and not re.search(r"\d{4,}", line) and not line.endswith("."):
            if line[0].isupper() and sum(c.isalpha() for c in line) >= 4:
                words = line.split()
                if 2 <= len(words) <= 8:
                    return line
    return previous_section or "General"
