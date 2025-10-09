from __future__ import annotations

import logging

from src.ingestion.embedder import BGEEmbedder
from src.ingestion.store import PGVectorStore

logger = logging.getLogger(__name__)


class DenseSearcher:
    def __init__(self, store: PGVectorStore, embedder: BGEEmbedder) -> None:
        self._store = store
        self._embedder = embedder

    def search(
        self,
        query: str,
        k: int = 20,
        arxiv_ids: list[str] | None = None,
    ) -> list[dict]:
        query_vec = self._embedder.embed_query(query)
        results = self._store.search_by_embedding(query_vec, k=k, arxiv_ids=arxiv_ids)
        logger.debug("Dense search returned %d results for query: %.60s", len(results), query)
        return results
