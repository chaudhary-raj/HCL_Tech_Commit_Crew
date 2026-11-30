"""CLI script to ingest PDF annual reports and incrementally upsert into Qdrant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_settings, setup_logging
from ingestion.drive_loader import DriveLoader
from ingestion.pdf_loader import PDFIngestionPipeline
from rag.embeddings import EmbeddingModel
from rag.vector_store import VectorStore
from storage.metadata_store import MetadataStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest annual report PDFs and upsert into Qdrant.")
    parser.add_argument("--from-drive", action="store_true", help="Attempt to download PDFs from Google Drive first.")
    parser.add_argument("--reports-dir", type=str, default=None, help="Override directory containing PDF files.")
    parser.add_argument("--force", action="store_true", help="Re-ingest files even if hash already exists.")
    parser.add_argument("--skip-index", action="store_true", help="Only extract and chunk PDFs; skip Qdrant upsert.")
    parser.add_argument("--preprocessed", action="store_true", help="Load existing data/processed/*_chunks.json snapshots; skip all PDF extraction and chunking.")
    parser.add_argument("--preprocessed-dir", type=str, default=None, help="Override directory containing preprocessed chunk JSON files.")
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_directories()
    logger = setup_logging(settings.log_level)

    reports_dir = Path(args.reports_dir) if args.reports_dir else settings.data_directory

    if args.from_drive:
        loader = DriveLoader(
            folder_id=settings.google_drive_folder_id,
            target_dir=reports_dir,
            service_account_file=settings.google_service_account_file,
        )
        drive_res = loader.download_pdfs(overwrite=args.force)
        print(json.dumps({"drive_sync": drive_res}, indent=2))
        if drive_res.get("status") != "OK":
            logger.warning("Proceeding with any PDFs already present in %s", reports_dir)

    store = MetadataStore(settings.database_path)
    pipeline = PDFIngestionPipeline(settings=settings, store=store)
    if args.preprocessed:
        processed_dir = Path(args.preprocessed_dir) if args.preprocessed_dir else settings.processed_directory
        results = pipeline.ingest_preprocessed_directory(processed_dir=processed_dir)
    else:
        results = pipeline.ingest_directory(reports_dir=reports_dir, force=args.force)
    print(json.dumps({"ingestion_results": results}, indent=2))

    if not args.skip_index:
        embedder = EmbeddingModel(model_name=settings.embedding_model)
        vstore = VectorStore(
            index_dir=settings.index_directory,
            metadata_store=store,
            embedder=embedder,
            qdrant_url=settings.qdrant_url,
            qdrant_api_key=settings.qdrant_api_key,
            collection_name=settings.qdrant_collection_name,
        )
        index_res = vstore.index_chunks_incremental()
        print(json.dumps({"indexing_result": index_res}, indent=2))


if __name__ == "__main__":
    main()
