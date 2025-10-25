from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_bm25, get_claude, get_db, get_embedder
from src.api.schemas import EvalResponse
from src.generation.claude_client import ClaudeClient
from src.ingestion.embedder import BGEEmbedder
from src.ingestion.store import PGVectorStore
from src.retrieval.bm25_index import BM25Index

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/eval", tags=["eval"])


@router.get("", response_model=EvalResponse)
async def run_eval(
    eval_path: str = Query(default="data/eval/eval_set.jsonl"),
    db: PGVectorStore = Depends(get_db),
    embedder: BGEEmbedder = Depends(get_embedder),
    bm25: BM25Index = Depends(get_bm25),
    claude: ClaudeClient = Depends(get_claude),
) -> EvalResponse:
    from configs.settings import settings
    from eval.loader import load_eval_set
    from eval.reporter import run_full_eval
    from src.generation.context_assembler import assemble_context
    from src.generation.prompt_builder import SYSTEM_PROMPT, build_messages
    from src.retrieval.confidence import gate_by_confidence, normalise_scores
    from src.retrieval.dense_search import DenseSearcher
    from src.retrieval.dynamic_k import select_k
    from src.retrieval.fusion import merge_results

    path = Path(eval_path)

    dense = DenseSearcher(db, embedder)

    def retrieve_fn(question: str, paper_ids: list[str]) -> list[str]:
        k = select_k(question)
        bm25_results = bm25.search(question, k=k)
        if bm25_results:
            enriched = {c["chunk_id"]: c for c in db.get_chunks_by_ids([r["chunk_id"] for r in bm25_results])}
            for r in bm25_results:
                r.update(enriched.get(r["chunk_id"], {}))
        dense_results = dense.search(question, k=k, arxiv_ids=paper_ids or None)
        fused = merge_results(bm25_results, dense_results)
        normalise_scores(fused)
        gated = gate_by_confidence(fused, threshold=settings.confidence_threshold)
        return [r["chunk_id"] for r in gated]

    def generate_fn(question: str, paper_ids: list[str]) -> tuple[str, str]:
        chunk_ids = retrieve_fn(question, paper_ids)
        chunks = db.get_chunks_by_ids(chunk_ids)
        final, context_str = assemble_context(chunks)
        messages = build_messages(question, context_str)
        answer = claude.generate(messages, system=SYSTEM_PROMPT)
        return answer, context_str

    metrics = run_full_eval(path, retrieve_fn, generate_fn, claude)

    return EvalResponse(
        hit_rate=metrics.get("hit_rate", {}),
        mrr=metrics.get("mrr", 0.0),
        mean_faithfulness=metrics.get("mean_faithfulness", 0.0),
        mean_relevance=metrics.get("mean_relevance", 0.0),
        n_records=metrics.get("n_records", 0),
    )
