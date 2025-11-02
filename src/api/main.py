from __future__ import annotations

import logging
import logging.config
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import eval, graph, ingest, query
from src.api.schemas import HealthResponse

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
    from src.generation.claude_client import ClaudeClient
    from src.generation.gemini_client import GeminiClient
    from src.ingestion.embedder import BGEEmbedder
    from src.ingestion.store import PGVectorStore
    from src.retrieval.bm25_index import BM25Index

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

    if settings.gemini_api_key:
        llm = GeminiClient(api_key=settings.gemini_api_key, max_tokens=settings.claude_max_tokens, model=settings.gemini_model)
        logger.info("Using Gemini (%s)", settings.gemini_model)
    else:
        llm = ClaudeClient(api_key=settings.anthropic_api_key, max_tokens=settings.claude_max_tokens)
        logger.info("Using Claude (%s)", ClaudeClient.MODEL)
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
        db: "PGVectorStore" = app.state.db
        bm25: "BM25Index" = app.state.bm25_index
        return HealthResponse(
            status="ok",
            bm25_built=bm25.is_built(),
            db_connected=db._conn is not None and not db._conn.closed,
        )

    return app


app = create_app()
