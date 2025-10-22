from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import get_claude, get_db
from src.api.schemas import GraphResponse
from src.generation.claude_client import ClaudeClient
from src.ingestion.store import PGVectorStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/graph", tags=["graph"])


@router.get("/{paper_id}", response_model=GraphResponse)
async def get_knowledge_graph(
    paper_id: str,
    db: PGVectorStore = Depends(get_db),
    claude: ClaudeClient = Depends(get_claude),
) -> GraphResponse:
    from src.graph.concept_extractor import extract_triples_from_paper
    from src.graph.graph_builder import KnowledgeGraph
    from src.graph.graph_exporter import export_to_html

    if not db.paper_exists(paper_id):
        raise HTTPException(status_code=404, detail=f"Paper not found: {paper_id}")

    chunks = db.get_all_chunks(arxiv_id=paper_id)
    if not chunks:
        raise HTTPException(status_code=404, detail=f"No chunks found for paper: {paper_id}")

    triples = extract_triples_from_paper(paper_id, chunks, claude, max_chunks=20)
    kg = KnowledgeGraph()
    kg.add_triples(triples)

    html = export_to_html(kg, paper_id)

    return GraphResponse(
        arxiv_id=paper_id,
        html=html,
        node_count=kg.node_count(),
        edge_count=kg.edge_count(),
    )
