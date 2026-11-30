"""CLI script to cleanly rebuild the Qdrant vector collection from MetadataStore."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_settings, setup_logging
from rag.embeddings import EmbeddingModel
from rag.vector_store import VectorStore
from storage.metadata_store import MetadataStore


def main() -> None:
    settings = get_settings()
    settings.ensure_directories()
    setup_logging(settings.log_level)

    store = MetadataStore(settings.database_path)
    embedder = EmbeddingModel(model_name=settings.embedding_model)
    vstore = VectorStore(
        index_dir=settings.index_directory,
        metadata_store=store,
        embedder=embedder,
        qdrant_url=settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
        collection_name=settings.qdrant_collection_name,
    )
    result = vstore.rebuild()
    print(json.dumps({"rebuild_result": result}, indent=2))


if __name__ == "__main__":
    main()
