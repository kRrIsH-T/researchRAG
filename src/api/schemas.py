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
    job_id: str | None = None
    status: str = "queued"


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
    provider: str | None = None
    estimated_cost_usd: float | None = None
    usage: dict | None = None
    retrieval_latency_ms: float | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    paper_ids: list[str] | None = None
    k: int = Field(10, ge=1, le=50)


class CitationVerifyRequest(BaseModel):
    answer: str = Field(..., min_length=1)
    chunk_ids: list[str] = Field(..., min_length=1, max_length=50)


class FeedbackRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    answer: str = Field(..., min_length=1)
    rating: int = Field(..., ge=1, le=5)
    paper_ids: list[str] = Field(default_factory=list)
    notes: str | None = Field(None, max_length=2000)


class EvalResponse(BaseModel):
    retrieval: dict
    generation: dict
    summary: str


class GraphResponse(BaseModel):
    arxiv_id: str
    html: str
    node_count: int
    edge_count: int


class HealthResponse(BaseModel):
    status: str
    bm25_built: bool
    db_connected: bool
    providers: dict = Field(default_factory=dict)
    retrieval: dict = Field(default_factory=dict)
    llm_usage: dict = Field(default_factory=dict)
