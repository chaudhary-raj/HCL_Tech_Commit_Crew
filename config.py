"""Centralized configuration and logging setup for Annual Report Intelligence RAG (R2)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass
class Settings:
    """Application settings loaded exclusively from environment variables."""

    # OpenRouter LLM settings (OpenAI-compatible endpoint)
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "").strip())
    openrouter_base_url: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
        or "https://openrouter.ai/api/v1"
    )
    openrouter_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip()
        or "openai/gpt-4o-mini"
    )
    temperature: float = field(default_factory=lambda: _get_float("TEMPERATURE", 0.0))
    llm_timeout_seconds: float = field(default_factory=lambda: _get_float("LLM_TIMEOUT_SECONDS", 60.0))
    llm_max_retries: int = field(default_factory=lambda: _get_int("LLM_MAX_RETRIES", 3))
    enable_llm_verifier: bool = field(default_factory=lambda: _get_bool("ENABLE_LLM_VERIFIER", False))

    # Qdrant Vector Database settings (Cloud/Remote via QDRANT_URL+QDRANT_API_KEY, or local disk if URL empty)
    qdrant_url: Optional[str] = field(
        default_factory=lambda: os.getenv("QDRANT_URL", "").strip() or None
    )
    qdrant_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("QDRANT_API_KEY", "").strip() or None
    )
    qdrant_collection_name: str = field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION_NAME", "annual_reports_r2").strip()
        or "annual_reports_r2"
    )

    # Embedding & Chunking settings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
        or "BAAI/bge-small-en-v1.5"
    )
    chunk_size: int = field(default_factory=lambda: _get_int("CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP", 120))

    # Retrieval & Reranking settings
    vector_top_k: int = field(default_factory=lambda: _get_int("VECTOR_TOP_K", 8))
    bm25_top_k: int = field(default_factory=lambda: _get_int("BM25_TOP_K", 8))
    final_top_k: int = field(default_factory=lambda: _get_int("FINAL_TOP_K", 6))
    rrf_k: int = field(default_factory=lambda: _get_int("RRF_K", 60))
    enable_reranker: bool = field(default_factory=lambda: _get_bool("ENABLE_RERANKER", False))
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()
    )

    # Validation thresholds
    min_rrf_score: float = field(default_factory=lambda: _get_float("MIN_RRF_SCORE", 0.008))
    min_vector_score: float = field(default_factory=lambda: _get_float("MIN_VECTOR_SCORE", 0.30))
    min_keyword_overlap: float = field(default_factory=lambda: _get_float("MIN_KEYWORD_OVERLAP", 0.15))
    min_page_chars: int = field(default_factory=lambda: _get_int("MIN_PAGE_CHARS", 50))
    scanned_page_ratio_threshold: float = field(
        default_factory=lambda: _get_float("SCANNED_PAGE_RATIO_THRESHOLD", 0.50)
    )

    # Paths
    data_directory: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_DIRECTORY", "data/reports"))
    )
    extracted_directory: Path = field(
        default_factory=lambda: Path(os.getenv("EXTRACTED_DIRECTORY", "data/extracted"))
    )
    processed_directory: Path = field(
        default_factory=lambda: Path(os.getenv("PROCESSED_DIRECTORY", "data/processed"))
    )
    index_directory: Path = field(
        default_factory=lambda: Path(os.getenv("INDEX_DIRECTORY", "indexes"))
    )
    database_path: Path = field(
        default_factory=lambda: Path(os.getenv("DATABASE_PATH", "data/metadata.db"))
    )

    # Google Drive (optional)
    google_drive_folder_id: str = field(
        default_factory=lambda: os.getenv(
            "GOOGLE_DRIVE_FOLDER_ID", "1quMsgBI1zDUqiHrcNpZCFkjOQi8tDYau"
        ).strip()
    )
    google_service_account_file: Optional[str] = field(
        default_factory=lambda: os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "").strip() or None
    )

    # Logging & API
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _get_int("API_PORT", 8000))

    def ensure_directories(self) -> None:
        """Create required data and index directories if they do not exist."""
        for directory in (
            self.data_directory,
            self.extracted_directory,
            self.processed_directory,
            self.index_directory,
            self.database_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a fresh Settings instance from the current environment."""
    return Settings()


def setup_logging(level: Optional[str] = None) -> logging.Logger:
    """Configure root logger without exposing secrets."""
    log_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, log_level, logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("annual_report_rag")
