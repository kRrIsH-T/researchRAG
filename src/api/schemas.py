from __future__ import annotations

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    arxiv_ids: list[str] = Field(..., min_length=1, max_length=20)
    force_reindex: bool = False


class IngestResponse(BaseModel):
    ingested: list[str]
    skipped: list[str]
    failed: list[str]
    message: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    paper_ids: list[str] | None = None
    stream: bool = False
    k_override: int | None = Field(None, ge=1, le=50)


class CitationSchema(BaseModel):
    chunk_id: str
    arxiv_id: str
    title: str
    authors: list[str]
    published: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationSchema]
    references: str
    model: str
    tokens_used: int | None


class EvalResponse(BaseModel):
    hit_rate: dict[str, float]
    mrr: float
    mean_faithfulness: float
    mean_relevance: float
    n_records: int


class GraphResponse(BaseModel):
    arxiv_id: str
    html: str
    node_count: int
    edge_count: int


class HealthResponse(BaseModel):
    status: str
    bm25_built: bool
    db_connected: bool
