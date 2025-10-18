from __future__ import annotations

from fastapi import Request

from src.generation.claude_client import ClaudeClient
from src.ingestion.embedder import BGEEmbedder
from src.ingestion.store import PGVectorStore
from src.retrieval.bm25_index import BM25Index


def get_db(request: Request) -> PGVectorStore:
    return request.app.state.db


def get_embedder(request: Request) -> BGEEmbedder:
    return request.app.state.embedder


def get_bm25(request: Request) -> BM25Index:
    return request.app.state.bm25_index


def get_claude(request: Request) -> ClaudeClient:
    return request.app.state.claude_client
