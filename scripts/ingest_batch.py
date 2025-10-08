"""CLI: ingest one or more ArXiv papers into the vector store.

Usage:
    python scripts/ingest_batch.py --ids 1706.03762 2005.14165
    python scripts/ingest_batch.py --file ids.txt
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.settings import settings
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.embedder import BGEEmbedder
from src.ingestion.fetcher import ArxivFetcher
from src.ingestion.parser import PDFParser
from src.ingestion.store import PGVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def ingest_paper(
    arxiv_id: str,
    fetcher: ArxivFetcher,
    parser: PDFParser,
    chunker: RecursiveChunker,
    embedder: BGEEmbedder,
    store: PGVectorStore,
    force: bool = False,
) -> str:
    if store.paper_exists(arxiv_id) and not force:
        logger.info("Skipping %s (already ingested)", arxiv_id)
        return "skipped"

    logger.info("Fetching metadata: %s", arxiv_id)
    paper = fetcher.fetch_metadata(arxiv_id)

    logger.info("Downloading PDF: %s", arxiv_id)
    pdf_path = fetcher.download_pdf(paper)

    logger.info("Parsing PDF: %s", arxiv_id)
    doc = parser.parse(pdf_path, paper)
    parser.save(doc)

    logger.info("Chunking: %s (%d chars)", arxiv_id, doc.char_count)
    chunks = chunker.chunk(doc)
    logger.info("  → %d chunks", len(chunks))

    logger.info("Embedding chunks: %s", arxiv_id)
    chunk_vectors = embedder.embed_chunks(chunks)

    logger.info("Storing in DB: %s", arxiv_id)
    store.upsert_paper(paper)
    store.upsert_chunks(chunks)
    store.upsert_embeddings(chunk_vectors)

    logger.info("Done: %s", arxiv_id)
    return "ingested"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest ArXiv papers into ResearchPal.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", nargs="+", metavar="ARXIV_ID", help="One or more ArXiv IDs")
    group.add_argument("--file", type=Path, metavar="FILE", help="Text file with one ArXiv ID per line")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if already stored")
    args = parser.parse_args()

    arxiv_ids: list[str] = args.ids or [
        line.strip() for line in args.file.read_text().splitlines() if line.strip()
    ]

    fetcher = ArxivFetcher(download_dir=settings.data_raw_dir)
    pdf_parser = PDFParser(processed_dir=settings.data_processed_dir)
    chunker = RecursiveChunker()
    embedder = BGEEmbedder(device=settings.embedder_device, batch_size=settings.embedder_batch_size)

    store = PGVectorStore(dsn=settings.postgres_dsn)
    store.connect()
    try:
        results: dict[str, list[str]] = {"ingested": [], "skipped": [], "failed": []}
        for aid in arxiv_ids:
            try:
                status = ingest_paper(aid, fetcher, pdf_parser, chunker, embedder, store, args.force)
                results[status].append(aid)
            except Exception as exc:
                logger.error("Failed to ingest %s: %s", aid, exc)
                results["failed"].append(aid)
    finally:
        store.close()

    logger.info(
        "Summary — ingested: %d, skipped: %d, failed: %d",
        len(results["ingested"]),
        len(results["skipped"]),
        len(results["failed"]),
    )
    if results["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
