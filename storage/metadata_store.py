"""Persistent metadata store and source register backed by SQLite."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from storage.database import Database


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MetadataStore:
    """Manages document source register, extracted pages, and chunk metadata."""

    def __init__(self, db_path: str | Path) -> None:
        self.db = Database(db_path)

    # ------------------------------------------------------------------
    # Documents (Source Register)
    # ------------------------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            return dict(row) if row else None

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return dict(row) if row else None

    def upsert_document(self, doc: Dict[str, Any]) -> None:
        now = _utc_now()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, file_name, file_path, file_hash, file_size_bytes,
                    company, report_title, financial_year, total_pages,
                    machine_readable, ocr_required, low_text_pages, failed_pages,
                    status, error_message, source_type, source_uri, ingested_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    file_name=excluded.file_name,
                    file_path=excluded.file_path,
                    file_size_bytes=excluded.file_size_bytes,
                    company=excluded.company,
                    report_title=excluded.report_title,
                    financial_year=excluded.financial_year,
                    total_pages=excluded.total_pages,
                    machine_readable=excluded.machine_readable,
                    ocr_required=excluded.ocr_required,
                    low_text_pages=excluded.low_text_pages,
                    failed_pages=excluded.failed_pages,
                    status=excluded.status,
                    error_message=excluded.error_message,
                    source_type=excluded.source_type,
                    source_uri=excluded.source_uri,
                    updated_at=excluded.updated_at
                """,
                (
                    doc["doc_id"],
                    doc["file_name"],
                    str(doc["file_path"]),
                    doc["file_hash"],
                    int(doc.get("file_size_bytes", 0)),
                    doc["company"],
                    doc["report_title"],
                    doc["financial_year"],
                    int(doc.get("total_pages", 0)),
                    1 if doc.get("machine_readable", True) else 0,
                    1 if doc.get("ocr_required", False) else 0,
                    int(doc.get("low_text_pages", 0)),
                    int(doc.get("failed_pages", 0)),
                    doc.get("status", "PROCESSED"),
                    doc.get("error_message"),
                    doc.get("source_type", "local"),
                    doc.get("source_uri"),
                    doc.get("ingested_at", now),
                    now,
                ),
            )

    def list_documents(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE status = ? ORDER BY company, financial_year",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY company, financial_year"
                ).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["machine_readable"] = bool(item["machine_readable"])
                item["ocr_required"] = bool(item["ocr_required"])
                result.append(item)
            return result

    def get_available_companies(self) -> List[str]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT company FROM documents WHERE status IN ('PROCESSED', 'INDEXED') ORDER BY company"
            ).fetchall()
            return [r["company"] for r in rows]

    def get_available_financial_years(self) -> List[str]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT financial_year FROM documents WHERE status IN ('PROCESSED', 'INDEXED') ORDER BY financial_year"
            ).fetchall()
            return [r["financial_year"] for r in rows]

    def update_document_status(
        self, doc_id: str, status: str, error_message: Optional[str] = None
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE documents SET status = ?, error_message = ?, updated_at = ? WHERE doc_id = ?",
                (status, error_message, _utc_now(), doc_id),
            )

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------
    def save_pages(self, doc_id: str, pages: List[Dict[str, Any]]) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM pages WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO pages (
                    page_uid, doc_id, company, report_title, financial_year,
                    pdf_page, printed_page, section, text, char_count,
                    has_tables, extraction_status, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        f"{doc_id}_p{p['pdf_page']}",
                        doc_id,
                        p["company"],
                        p["report_title"],
                        p["financial_year"],
                        int(p["pdf_page"]),
                        str(p["printed_page"]) if p.get("printed_page") is not None else None,
                        p.get("section") or "General",
                        p.get("text", ""),
                        int(p.get("char_count", len(p.get("text", "")))),
                        1 if p.get("has_tables", False) else 0,
                        p.get("extraction_status", "OK"),
                        p.get("error_message"),
                    )
                    for p in pages
                ],
            )

    def get_pages(self, doc_id: str) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pages WHERE doc_id = ? ORDER BY pdf_page", (doc_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Chunks
    # ------------------------------------------------------------------
    def save_chunks(self, doc_id: str, chunks: List[Dict[str, Any]]) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, company, report_title, financial_year,
                    pdf_page, pdf_pages_json, printed_page, printed_pages_json,
                    section, chunk_index, token_count, has_table, chunk_text, vector_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["chunk_id"],
                        doc_id,
                        c["company"],
                        c["report_title"],
                        c["financial_year"],
                        int(c["pdf_page"]),
                        json.dumps(c.get("pdf_pages", [int(c["pdf_page"])])),
                        str(c["printed_page"]) if c.get("printed_page") is not None else None,
                        json.dumps(
                            c.get(
                                "printed_pages",
                                [c["printed_page"]] if c.get("printed_page") is not None else [],
                            )
                        ),
                        c.get("section") or "General",
                        int(c.get("chunk_index", 0)),
                        int(c.get("token_count", 0)),
                        1 if c.get("has_table", False) else 0,
                        c["chunk_text"],
                        c.get("vector_id"),
                    )
                    for c in chunks
                ],
            )

    def update_chunk_vector_ids(self, mapping: Dict[str, int]) -> None:
        with self.db.connect() as conn:
            conn.executemany(
                "UPDATE chunks SET vector_id = ? WHERE chunk_id = ?",
                [(int(vid), cid) for cid, vid in mapping.items()],
            )

    def _hydrate_chunk(self, row: Any) -> Dict[str, Any]:
        item = dict(row)
        item["pdf_pages"] = json.loads(item.pop("pdf_pages_json", "[]"))
        item["printed_pages"] = json.loads(item.pop("printed_pages_json", "[]"))
        item["has_table"] = bool(item.get("has_table", 0))
        return item

    def get_chunk(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
            return self._hydrate_chunk(row) if row else None

    def get_chunks_by_ids(self, chunk_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
            return {r["chunk_id"]: self._hydrate_chunk(r) for r in rows}

    def list_chunks(
        self,
        company: Optional[str] = None,
        financial_year: Optional[str] = None,
        report_title: Optional[str] = None,
        section: Optional[str] = None,
        pdf_page: Optional[int] = None,
        doc_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if doc_id:
            clauses.append("doc_id = ?")
            params.append(doc_id)
        if company:
            clauses.append("LOWER(company) = LOWER(?)")
            params.append(company)
        if financial_year:
            clauses.append("LOWER(financial_year) = LOWER(?)")
            params.append(financial_year)
        if report_title:
            clauses.append("LOWER(report_title) LIKE LOWER(?)")
            params.append(f"%{report_title}%")
        if section:
            clauses.append("LOWER(section) LIKE LOWER(?)")
            params.append(f"%{section}%")
        if pdf_page is not None:
            clauses.append("pdf_page = ?")
            params.append(int(pdf_page))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks {where_sql} ORDER BY doc_id, chunk_index",
                params,
            ).fetchall()
            return [self._hydrate_chunk(r) for r in rows]

    def get_unindexed_chunks(self) -> List[Dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE vector_id IS NULL ORDER BY doc_id, chunk_index"
            ).fetchall()
            return [self._hydrate_chunk(r) for r in rows]

    def reset_vector_ids(self) -> None:
        with self.db.connect() as conn:
            conn.execute("UPDATE chunks SET vector_id = NULL")

    def count_chunks(self) -> int:
        with self.db.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
            return int(row["cnt"]) if row else 0
