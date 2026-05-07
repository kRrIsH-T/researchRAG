from __future__ import annotations

import logging
import logging.config
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.error_handlers import register_error_handlers
from src.api.routers import eval, graph, ingest, query
from src.api.schemas import HealthResponse
from src.generation.usage import usage_tracker

logger = logging.getLogger(__name__)

_LOG_CONFIG = "configs/logging.yaml"


def _setup_logging() -> None:
    try:
        with open(_LOG_CONFIG) as f:
            config = yaml.safe_load(f)
        logging.config.dictConfig(config)
    except FileNotFoundError:
        logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    _setup_logging()
    from configs.settings import settings
    from src.generation.llm_client import get_llm_client
    from src.ingestion.embedder import BGEEmbedder
    from src.ingestion.store import PGVectorStore
    from src.retrieval.bm25_index import BM25Index
    from src.retrieval.hybrid import HybridRetriever
    from src.retrieval.reranker import CrossEncoderReranker

    logger.info("Starting ResearchPal API")

    db = PGVectorStore(dsn=settings.postgres_dsn)
    db.connect()
    app.state.db = db

    embedder = BGEEmbedder(device=settings.embedder_device, batch_size=settings.embedder_batch_size)
    app.state.embedder = embedder

    bm25 = BM25Index()
    chunks = db.get_all_chunks()
    if chunks:
        bm25.build(chunks)
        logger.info("BM25 index built with %d chunks on startup", len(chunks))
    app.state.bm25_index = bm25

    reranker = None
    if settings.reranker_enabled:
        try:
            reranker = CrossEncoderReranker(
                settings.reranker_model,
                weight=settings.reranker_weight,
                device=settings.embedder_device,
            )
        except Exception:
            logger.exception("Reranker unavailable; continuing with fused BM25+dense ranking")
    app.state.retriever = HybridRetriever(
        db,
        embedder,
        bm25,
        k_constant=settings.rrf_k_constant,
        bm25_weight=settings.bm25_weight,
        dense_weight=settings.dense_weight,
        confidence_threshold=settings.confidence_threshold,
        candidate_multiplier=settings.retrieval_candidate_multiplier,
        query_expansion_enabled=settings.query_expansion_enabled,
        reranker=reranker,
        neighbor_window=settings.neighbor_window,
        cache_ttl_seconds=settings.retrieval_cache_ttl_seconds,
    )

    llm = get_llm_client(max_tokens=settings.claude_max_tokens)
    logger.info("Configured LLM providers: %s", ", ".join(llm.health()))
    app.state.claude_client = llm

    logger.info("ResearchPal API ready")
    yield

    logger.info("Shutting down ResearchPal API")
    db.close()


def create_app() -> FastAPI:
    from configs.settings import settings

    app = FastAPI(
        title="ResearchPal",
        description="Multi-document RAG over ArXiv papers",
        version="0.1.0",
        lifespan=lifespan,
    )
    register_error_handlers(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    prefix = "/api/v1"
    app.include_router(ingest.router, prefix=prefix)
    app.include_router(query.router, prefix=prefix)
    app.include_router(eval.router, prefix=prefix)
    app.include_router(graph.router, prefix=prefix)

    @app.get("/healthz", response_model=HealthResponse, tags=["health"])
    async def health() -> HealthResponse:
        db = app.state.db
        bm25 = app.state.bm25_index
        return HealthResponse(
            status="ok",
            bm25_built=bm25.is_built(),
            db_connected=db._conn is not None and not db._conn.closed,
            providers=app.state.claude_client.health(),
            retrieval=app.state.retriever.stats(),
            llm_usage=usage_tracker.snapshot(),
        )

    return app


app = create_app()
