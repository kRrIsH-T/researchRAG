from __future__ import annotations

import json
import logging
import uuid

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from eval.generation_eval import citation_metrics
from src.api.dependencies import get_claude, get_db, get_retriever
from src.api.schemas import (
    CitationSchema,
    CitationVerifyRequest,
    FeedbackRequest,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
)
from src.generation.citation_extractor import extract_cited_chunk_ids, resolve_citations
from src.generation.context_assembler import assemble_context
from src.generation.errors import LLMProviderError
from src.generation.formatter import format_response
from src.generation.prompt_builder import SYSTEM_PROMPT, build_messages
from src.generation.resilience import ResilientLLMClient
from src.ingestion.store import PGVectorStore
from src.retrieval.dynamic_k import select_k
from src.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/query", tags=["query"])


@router.post("/retrieve")
async def retrieve_evidence(
    request: RetrieveRequest,
    retriever: HybridRetriever = Depends(get_retriever),
) -> dict:
    """Inspect ranked evidence without spending LLM quota."""
    result = await run_in_threadpool(
        retriever.retrieve, request.query, request.paper_ids, request.k
    )
    return {
        "query": request.query,
        "expanded_query": result.expanded_query,
        "latency_ms": round(result.latency_seconds * 1000, 3),
        "candidate_count": result.candidate_count,
        "cache_hit": result.cache_hit,
        "chunks": result.chunks,
    }


@router.post("/verify-citations")
async def verify_citations(
    request: CitationVerifyRequest,
    db: PGVectorStore = Depends(get_db),
) -> dict:
    chunks = await run_in_threadpool(db.get_chunks_by_ids, request.chunk_ids)
    # Also accept the public numbered format, where chunk_ids defines [1], [2], ...
    raw_answer = request.answer
    for number, chunk_id in reversed(list(enumerate(request.chunk_ids, start=1))):
        raw_answer = raw_answer.replace(f"[{number}]", f"[CITE:{chunk_id}]")
    return {**citation_metrics(raw_answer, chunks), "usable_chunks": len(chunks)}


@router.post("/feedback", status_code=201)
async def submit_feedback(
    request: FeedbackRequest,
    db: PGVectorStore = Depends(get_db),
) -> dict:
    feedback_id = str(uuid.uuid4())
    await run_in_threadpool(
        db.save_feedback,
        feedback_id,
        request.query,
        request.answer,
        request.rating,
        request.paper_ids,
        request.notes,
    )
    return {"feedback_id": feedback_id, "status": "recorded"}


@router.get("/feedback/summary")
async def get_feedback_summary(db: PGVectorStore = Depends(get_db)) -> dict:
    return await run_in_threadpool(db.feedback_summary)


def _paper_metadata(db: PGVectorStore, chunks: list[dict]) -> dict[str, dict]:
    papers = {}
    for arxiv_id in sorted({chunk.get("arxiv_id", "") for chunk in chunks}):
        metadata = db.get_paper_metadata(arxiv_id)
        if metadata:
            papers[arxiv_id] = metadata
    return papers


def _run_rag(
    query: str,
    paper_ids: list[str] | None,
    k: int,
    db: PGVectorStore,
    retriever: HybridRetriever,
    llm: ResilientLLMClient,
) -> tuple[str, list[dict], dict[str, dict], float]:
    retrieval = retriever.retrieve(query, paper_ids, k)
    final_chunks, context_str = assemble_context(retrieval.chunks)
    messages = build_messages(query, context_str)
    raw_answer = llm.generate(messages, system=SYSTEM_PROMPT)
    return raw_answer, final_chunks, _paper_metadata(db, final_chunks), retrieval.latency_seconds


@router.post("", response_model=QueryResponse)
async def query_papers(
    request: QueryRequest,
    db: PGVectorStore = Depends(get_db),
    retriever: HybridRetriever = Depends(get_retriever),
    llm: ResilientLLMClient = Depends(get_claude),
):
    from configs.settings import settings

    k = request.k_override or select_k(
        request.query,
        k_min=settings.k_min,
        k_max=settings.k_max,
        base_k=settings.k_base,
    )

    if request.stream:
        retrieval = await run_in_threadpool(
            retriever.retrieve, request.query, request.paper_ids, k
        )
        _, context_str = assemble_context(retrieval.chunks)
        messages = build_messages(request.query, context_str)

        def event_stream():
            try:
                for delta in llm.generate_stream(messages, system=SYSTEM_PROMPT):
                    yield f"data: {json.dumps({'delta': delta})}\n\n"
                yield "data: [DONE]\n\n"
            except LLMProviderError as exc:
                payload = {
                    "error": str(exc),
                    "provider": exc.provider,
                    "retry_after": exc.retry_after,
                }
                yield f"event: error\ndata: {json.dumps(payload)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    raw_answer, final_chunks, papers, retrieval_latency = await run_in_threadpool(
        _run_rag,
        request.query,
        request.paper_ids,
        k,
        db,
        retriever,
        llm,
    )

    chunk_ids = extract_cited_chunk_ids(raw_answer)
    citations = resolve_citations(chunk_ids, final_chunks, papers)
    usage = llm.last_usage.to_dict() if llm.last_usage else None
    rag_response = format_response(
        raw_answer,
        citations,
        final_chunks,
        tokens_used=llm.last_usage.total_tokens if llm.last_usage else None,
        model=llm.model_name,
        provider=llm.provider_name,
        cost_usd=(
            llm.last_usage.cost_usd
            if llm.last_usage and llm.last_usage.cost_available
            else None
        ),
        usage=usage,
    )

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
        provider=rag_response.provider,
        estimated_cost_usd=rag_response.cost_usd,
        usage=rag_response.usage,
        retrieval_latency_ms=round(retrieval_latency * 1000, 3),
    )
