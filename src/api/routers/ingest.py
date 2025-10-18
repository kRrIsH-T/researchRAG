from __future__ import annotations

import logging

from fastapi import APIRouter, BackgroundTasks, Depends

from src.api.dependencies import get_bm25, get_db, get_embedder
from src.api.schemas import IngestRequest, IngestResponse
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.embedder import BGEEmbedder
from src.ingestion.fetcher import ArxivFetcher
from src.ingestion.parser import PDFParser
from src.ingestion.store import PGVectorStore
from src.retrieval.bm25_index import BM25Index

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ingest", tags=["ingestion"])


def _run_ingestion(
    arxiv_ids: list[str],
    force: bool,
    db: PGVectorStore,
    embedder: BGEEmbedder,
    bm25: BM25Index,
) -> None:
    from configs.settings import settings

    fetcher = ArxivFetcher(download_dir=settings.data_raw_dir)
    parser = PDFParser(processed_dir=settings.data_processed_dir)
    chunker = RecursiveChunker()

    for aid in arxiv_ids:
        try:
            if db.paper_exists(aid) and not force:
                continue
            paper = fetcher.fetch_metadata(aid)
            pdf_path = fetcher.download_pdf(paper)
            doc = parser.parse(pdf_path, paper)
            parser.save(doc)
            chunks = chunker.chunk(doc)
            chunk_vectors = embedder.embed_chunks(chunks)
            db.upsert_paper(paper)
            db.upsert_chunks(chunks)
            db.upsert_embeddings(chunk_vectors)
            # Rebuild BM25 with new chunks
            bm25.add_chunks([{"chunk_id": c.chunk_id, "text": c.text, "arxiv_id": c.arxiv_id, "chunk_index": c.chunk_index} for c in chunks])
            logger.info("Ingested: %s", aid)
        except Exception as exc:
            logger.error("Ingestion failed for %s: %s", aid, exc)


@router.post("", response_model=IngestResponse, status_code=202)
async def ingest_papers(
    request: IngestRequest,
    background_tasks: BackgroundTasks,
    db: PGVectorStore = Depends(get_db),
    embedder: BGEEmbedder = Depends(get_embedder),
    bm25: BM25Index = Depends(get_bm25),
) -> IngestResponse:
    ingested, skipped, failed = [], [], []

    for aid in request.arxiv_ids:
        if db.paper_exists(aid) and not request.force_reindex:
            skipped.append(aid)
        else:
            ingested.append(aid)

    if ingested:
        background_tasks.add_task(
            _run_ingestion,
            ingested,
            request.force_reindex,
            db,
            embedder,
            bm25,
        )

    total = len(request.arxiv_ids)
    return IngestResponse(
        ingested=ingested,
        skipped=skipped,
        failed=failed,
        message=f"Queued {len(ingested)}/{total} papers for ingestion; {len(skipped)} skipped.",
    )
