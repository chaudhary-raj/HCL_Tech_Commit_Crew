"""FastAPI application entrypoint and runtime dependency container (OpenRouter + Qdrant)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from config import Settings, get_settings, setup_logging
from llm.openrouter_client import OpenRouterClient
from rag.answer_generator import AnswerGenerator
from rag.embeddings import EmbeddingModel
from rag.hybrid_retriever import HybridRetriever
from rag.keyword_retriever import KeywordRetriever
from rag.reranker import CrossEncoderReranker
from rag.vector_retriever import VectorRetriever
from rag.vector_store import VectorStore
from storage.metadata_store import MetadataStore


@dataclass
class AppRuntime:
    """Holds initialized pipeline services attached to FastAPI app.state."""

    settings: Settings
    metadata_store: MetadataStore
    embedder: Any
    vector_store: VectorStore
    hybrid_retriever: HybridRetriever
    llm_client: Any
    answer_generator: AnswerGenerator


def build_runtime(
    settings: Optional[Settings] = None,
    embedder: Optional[Any] = None,
    llm_client: Optional[Any] = None,
) -> AppRuntime:
    """Construct all interconnected R2 RAG components from Settings."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    setup_logging(cfg.log_level)

    store = MetadataStore(cfg.database_path)
    emb = embedder or EmbeddingModel(model_name=cfg.embedding_model)
    vstore = VectorStore(
        index_dir=cfg.index_directory,
        metadata_store=store,
        embedder=emb,
        qdrant_url=cfg.qdrant_url,
        qdrant_api_key=cfg.qdrant_api_key,
        collection_name=cfg.qdrant_collection_name,
    )
    if vstore.is_ready:
        vstore.load()

    vec_ret = VectorRetriever(vector_store=vstore, embedder=emb)
    kw_ret = KeywordRetriever(metadata_store=store)
    reranker = CrossEncoderReranker(model_name=cfg.reranker_model, enabled=cfg.enable_reranker)
    hybrid = HybridRetriever(
        vector_retriever=vec_ret,
        keyword_retriever=kw_ret,
        reranker=reranker,
        vector_top_k=cfg.vector_top_k,
        bm25_top_k=cfg.bm25_top_k,
        final_top_k=cfg.final_top_k,
        rrf_k=cfg.rrf_k,
    )
    llm = llm_client or OpenRouterClient(cfg)
    generator = AnswerGenerator(
        settings=cfg,
        metadata_store=store,
        hybrid_retriever=hybrid,
        llm_client=llm,
    )
    return AppRuntime(
        settings=cfg,
        metadata_store=store,
        embedder=emb,
        vector_store=vstore,
        hybrid_retriever=hybrid,
        llm_client=llm,
        answer_generator=generator,
    )


def create_app(runtime: Optional[AppRuntime] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Annual Report Intelligence RAG API (R2)",
        description=(
            "Evidence-validated hybrid RAG backend (Qdrant + BM25 + RRF + OpenRouter) "
            "for analyzing NSE-listed IT company annual reports with page-level citations."
        ),
        version="1.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.runtime = runtime or build_runtime()
    app.include_router(router)
    return app


app = create_app()
