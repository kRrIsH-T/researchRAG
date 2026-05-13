from __future__ import annotations

import time
from pathlib import Path

from fastapi import APIRouter, Depends, Query
from starlette.concurrency import run_in_threadpool

from eval.generation_eval import GenerationObservation
from eval.reporter import run_full_eval
from src.api.dependencies import get_claude, get_embedder, get_retriever
from src.api.schemas import EvalResponse
from src.generation.context_assembler import assemble_context
from src.generation.prompt_builder import SYSTEM_PROMPT, build_messages
from src.generation.resilience import ResilientLLMClient
from src.ingestion.embedder import BGEEmbedder
from src.retrieval.hybrid import HybridRetriever

router = APIRouter(prefix="/eval", tags=["eval"])


def _evaluate(
    path: Path,
    output_path: Path | None,
    retriever: HybridRetriever,
    embedder: BGEEmbedder,
    llm: ResilientLLMClient,
) -> dict:
    def retrieve_fn(question: str, paper_ids: list[str]) -> list[str]:
        result = retriever.retrieve(question, paper_ids or None, 10)
        return [row["chunk_id"] for row in result.chunks]

    def generate_fn(question: str, paper_ids: list[str]) -> GenerationObservation:
        started = time.perf_counter()
        retrieval = retriever.retrieve(question, paper_ids or None, 10)
        chunks, context = assemble_context(retrieval.chunks)
        answer = llm.generate(build_messages(question, context), system=SYSTEM_PROMPT)
        usage = llm.last_usage
        return GenerationObservation(
            answer=answer,
            chunks=chunks,
            latency_seconds=time.perf_counter() - started,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            cost_usd=usage.cost_usd if usage else 0.0,
            usage_available=usage is not None,
            cost_available=usage.cost_available if usage else False,
        )

    def semantic_similarity(left: str, right: str) -> float:
        vectors = embedder.embed_documents([left, right])
        return max(0.0, min(1.0, sum(a * b for a, b in zip(*vectors))))

    return run_full_eval(
        path,
        retrieve_fn,
        generate_fn,
        semantic_similarity_fn=semantic_similarity,
        output_path=output_path,
    )


@router.get("", response_model=EvalResponse)
async def run_eval(
    eval_path: str = Query(default="data/eval/eval_set.jsonl"),
    output_path: str | None = Query(default="data/eval/latest_api_eval.json"),
    retriever: HybridRetriever = Depends(get_retriever),
    embedder: BGEEmbedder = Depends(get_embedder),
    llm: ResilientLLMClient = Depends(get_claude),
) -> EvalResponse:
    report = await run_in_threadpool(
        _evaluate,
        Path(eval_path),
        Path(output_path) if output_path else None,
        retriever,
        embedder,
        llm,
    )
    return EvalResponse(**report)
