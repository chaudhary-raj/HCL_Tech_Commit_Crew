"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    file_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    company TEXT NOT NULL,
    report_title TEXT NOT NULL,
    financial_year TEXT NOT NULL,
    total_pages INTEGER NOT NULL DEFAULT 0,
    machine_readable INTEGER NOT NULL DEFAULT 1,
    ocr_required INTEGER NOT NULL DEFAULT 0,
    low_text_pages INTEGER NOT NULL DEFAULT 0,
    failed_pages INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'PENDING',
    error_message TEXT,
    source_type TEXT NOT NULL DEFAULT 'local',
    source_uri TEXT,
    ingested_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pages (
    page_uid TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    company TEXT NOT NULL,
    report_title TEXT NOT NULL,
    financial_year TEXT NOT NULL,
    pdf_page INTEGER NOT NULL,
    printed_page TEXT,
    section TEXT,
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL DEFAULT 0,
    has_tables INTEGER NOT NULL DEFAULT 0,
    extraction_status TEXT NOT NULL DEFAULT 'OK',
    error_message TEXT,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    company TEXT NOT NULL,
    report_title TEXT NOT NULL,
    financial_year TEXT NOT NULL,
    pdf_page INTEGER NOT NULL,
    pdf_pages_json TEXT NOT NULL,
    printed_page TEXT,
    printed_pages_json TEXT NOT NULL,
    section TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    has_table INTEGER NOT NULL DEFAULT 0,
    chunk_text TEXT NOT NULL,
    vector_id INTEGER,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_documents_company ON documents(company);
CREATE INDEX IF NOT EXISTS idx_documents_fy ON documents(financial_year);
CREATE INDEX IF NOT EXISTS idx_pages_doc ON pages(doc_id, pdf_page);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_company_fy ON chunks(company, financial_year);
CREATE INDEX IF NOT EXISTS idx_chunks_vector_id ON chunks(vector_id);
"""


class Database:
    """Lightweight SQLite wrapper for the document source register and chunk store."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
