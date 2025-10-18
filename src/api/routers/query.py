from __future__ import annotations

import logging

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from src.api.dependencies import get_bm25, get_claude, get_db, get_embedder
from src.api.schemas import CitationSchema, QueryRequest, QueryResponse
from src.generation.citation_extractor import extract_cited_chunk_ids, resolve_citations
from src.generation.claude_client import ClaudeClient
from src.generation.context_assembler import assemble_context
from src.generation.formatter import format_response
from src.generation.prompt_builder import SYSTEM_PROMPT, build_messages
from src.ingestion.embedder import BGEEmbedder
from src.ingestion.store import PGVectorStore
from src.retrieval.bm25_index import BM25Index
from src.retrieval.confidence import gate_by_confidence, normalise_scores
from src.retrieval.dense_search import DenseSearcher
from src.retrieval.dynamic_k import select_k
from src.retrieval.fusion import merge_results

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/query", tags=["query"])


def _run_rag(
    query: str,
    paper_ids: list[str] | None,
    k: int,
    db: PGVectorStore,
    embedder: BGEEmbedder,
    bm25: BM25Index,
    claude: ClaudeClient,
) -> tuple[str, list[dict], dict[str, dict]]:
    from configs.settings import settings

    dense = DenseSearcher(db, embedder)
    bm25_results = bm25.search(query, k=k)
    dense_results = dense.search(query, k=k, arxiv_ids=paper_ids)

    # BM25 only has chunk_id + score; enrich with text/arxiv_id from DB
    if bm25_results:
        bm25_chunk_ids = [r["chunk_id"] for r in bm25_results]
        enriched = {c["chunk_id"]: c for c in db.get_chunks_by_ids(bm25_chunk_ids)}
        for r in bm25_results:
            r.update(enriched.get(r["chunk_id"], {}))

    fused = merge_results(bm25_results, dense_results, k_constant=settings.rrf_k_constant)
    normalise_scores(fused)
    gated = gate_by_confidence(fused, threshold=settings.confidence_threshold)
    final_chunks, context_str = assemble_context(gated)

    # Collect paper metadata for citations
    arxiv_ids = list({c.get("arxiv_id", "") for c in final_chunks})
    papers = {}
    for aid in arxiv_ids:
        meta = db.get_paper_metadata(aid)
        if meta:
            papers[aid] = meta

    messages = build_messages(query, context_str)
    raw_answer = claude.generate(messages, system=SYSTEM_PROMPT)

    return raw_answer, final_chunks, papers


@router.post("", response_model=QueryResponse)
async def query_papers(
    request: QueryRequest,
    db: PGVectorStore = Depends(get_db),
    embedder: BGEEmbedder = Depends(get_embedder),
    bm25: BM25Index = Depends(get_bm25),
    claude: ClaudeClient = Depends(get_claude),
):
    from configs.settings import settings

    k = request.k_override or select_k(
        request.query, k_min=settings.k_min, k_max=settings.k_max, base_k=settings.k_base
    )

    if request.stream:
        # Streaming path: run retrieval synchronously, stream generation
        dense = DenseSearcher(db, embedder)
        bm25_results = bm25.search(request.query, k=k)
        dense_results = dense.search(request.query, k=k, arxiv_ids=request.paper_ids)

        if bm25_results:
            bm25_chunk_ids = [r["chunk_id"] for r in bm25_results]
            enriched = {c["chunk_id"]: c for c in db.get_chunks_by_ids(bm25_chunk_ids)}
            for r in bm25_results:
                r.update(enriched.get(r["chunk_id"], {}))

        fused = merge_results(bm25_results, dense_results)
        normalise_scores(fused)
        gated = gate_by_confidence(fused, threshold=settings.confidence_threshold)
        _, context_str = assemble_context(gated)
        messages = build_messages(request.query, context_str)

        def event_stream():
            for delta in claude.generate_stream(messages, system=SYSTEM_PROMPT):
                yield f"data: {delta}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    raw_answer, final_chunks, papers = _run_rag(
        request.query, request.paper_ids, k, db, embedder, bm25, claude
    )

    chunk_ids = extract_cited_chunk_ids(raw_answer)
    citations = resolve_citations(chunk_ids, final_chunks, papers)
    rag_response = format_response(raw_answer, citations, final_chunks)

    return QueryResponse(
        answer=rag_response.answer,
        citations=[
            CitationSchema(
                chunk_id=c.chunk_id,
                arxiv_id=c.arxiv_id,
                title=c.title,
                authors=c.authors,
                published=c.published.isoformat(),
            )
            for c in rag_response.citations
        ],
        references=rag_response.references,
        model=rag_response.model,
        tokens_used=rag_response.tokens_used,
    )
