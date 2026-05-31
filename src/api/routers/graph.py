from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from starlette.concurrency import run_in_threadpool

from src.api.dependencies import get_claude, get_db
from src.api.schemas import GraphResponse
from src.generation.resilience import ResilientLLMClient
from src.ingestion.store import PGVectorStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/graph", tags=["graph"])


@router.get("/{paper_id}", response_model=GraphResponse)
async def get_knowledge_graph(
    paper_id: str,
    db: PGVectorStore = Depends(get_db),
    claude: ResilientLLMClient = Depends(get_claude),
) -> GraphResponse:
    from src.graph.concept_extractor import extract_triples_from_paper
    from src.graph.graph_builder import KnowledgeGraph
    from src.graph.graph_exporter import export_to_html

    if not await run_in_threadpool(db.paper_exists, paper_id):
        raise HTTPException(status_code=404, detail=f"Paper not found: {paper_id}")

    chunks = await run_in_threadpool(db.get_all_chunks, paper_id)
    if not chunks:
        raise HTTPException(status_code=404, detail=f"No chunks found for paper: {paper_id}")

    triples = await run_in_threadpool(
        extract_triples_from_paper, paper_id, chunks, claude, 20
    )
    kg = KnowledgeGraph()
    kg.add_triples(triples)

    html = export_to_html(kg, paper_id)

    return GraphResponse(
        arxiv_id=paper_id,
        html=html,
        node_count=kg.node_count(),
        edge_count=kg.edge_count(),
    )
