from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass

from src.ingestion.embedder import BGEEmbedder
from src.ingestion.store import PGVectorStore
from src.retrieval.bm25_index import BM25Index
from src.retrieval.confidence import calibrate_scores, gate_by_confidence
from src.retrieval.dense_search import DenseSearcher
from src.retrieval.fusion import merge_results
from src.retrieval.query_expansion import expand_query
from src.retrieval.reranker import CrossEncoderReranker


@dataclass(slots=True)
class RetrievalResult:
    chunks: list[dict]
    expanded_query: str
    latency_seconds: float
    candidate_count: int
    cache_hit: bool = False


class HybridRetriever:
    def __init__(
        self,
        store: PGVectorStore,
        embedder: BGEEmbedder,
        bm25: BM25Index,
        *,
        k_constant: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        confidence_threshold: float = 0.45,
        candidate_multiplier: int = 3,
        query_expansion_enabled: bool = True,
        reranker: CrossEncoderReranker | None = None,
        neighbor_window: int = 0,
        cache_ttl_seconds: int = 300,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25
        self.dense = DenseSearcher(store, embedder)
        self.k_constant = k_constant
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.confidence_threshold = confidence_threshold
        self.candidate_multiplier = max(candidate_multiplier, 1)
        self.query_expansion_enabled = query_expansion_enabled
        self.reranker = reranker
        self.neighbor_window = max(neighbor_window, 0)
        self.cache_ttl_seconds = max(cache_ttl_seconds, 0)
        self._cache: dict[tuple, tuple[float, RetrievalResult]] = {}
        self._lock = threading.Lock()
        self._requests = 0
        self._cache_hits = 0
        self._latency_seconds = 0.0

    def _cache_key(self, query: str, paper_ids: list[str] | None, k: int) -> tuple:
        return query, tuple(sorted(paper_ids or [])), k

    def retrieve(self, query: str, paper_ids: list[str] | None, k: int) -> RetrievalResult:
        started = time.perf_counter()
        key = self._cache_key(query, paper_ids, k)
        if self.cache_ttl_seconds:
            with self._lock:
                cached = self._cache.get(key)
            if cached and time.monotonic() - cached[0] <= self.cache_ttl_seconds:
                result = copy.deepcopy(cached[1])
                result.cache_hit = True
                result.latency_seconds = time.perf_counter() - started
                with self._lock:
                    self._requests += 1
                    self._cache_hits += 1
                    self._latency_seconds += result.latency_seconds
                return result

        lexical_query = expand_query(query) if self.query_expansion_enabled else query
        candidate_k = max(k * self.candidate_multiplier, k)
        bm25_rows = self.bm25.search(lexical_query, k=candidate_k, arxiv_ids=paper_ids)
        if bm25_rows:
            enriched = {
                row["chunk_id"]: row
                for row in self.store.get_chunks_by_ids([row["chunk_id"] for row in bm25_rows])
            }
            for row in bm25_rows:
                row.update(enriched.get(row["chunk_id"], {}))
        dense_rows = self.dense.search(query, k=candidate_k, arxiv_ids=paper_ids)
        fused = merge_results(
            bm25_rows,
            dense_rows,
            k_constant=self.k_constant,
            bm25_weight=self.bm25_weight,
            dense_weight=self.dense_weight,
        )
        calibrate_scores(
            fused,
            k_constant=self.k_constant,
            total_weight=self.bm25_weight + self.dense_weight,
        )
        if self.reranker:
            fused = self.reranker.rerank(query, fused, limit=candidate_k)
        gated = gate_by_confidence(fused, threshold=self.confidence_threshold)
        selected = gated[:k]
        for rank, row in enumerate(selected, start=1):
            row["retrieval_rank"] = rank
        if self.neighbor_window:
            existing = {row["chunk_id"] for row in selected}
            for neighbor in self.store.get_neighbor_chunks(selected, self.neighbor_window):
                if neighbor["chunk_id"] not in existing:
                    neighbor["rrf_score"] = 0.0
                    neighbor["retrieval_sources"] = ["neighbor"]
                    neighbor["retrieval_rank"] = len(selected) + 1
                    selected.append(neighbor)
                    existing.add(neighbor["chunk_id"])
        result = RetrievalResult(
            chunks=selected,
            expanded_query=lexical_query,
            latency_seconds=time.perf_counter() - started,
            candidate_count=len(fused),
        )
        if self.cache_ttl_seconds:
            with self._lock:
                self._cache[key] = (time.monotonic(), copy.deepcopy(result))
                self._requests += 1
                self._latency_seconds += result.latency_seconds
        else:
            with self._lock:
                self._requests += 1
                self._latency_seconds += result.latency_seconds
        return result

    def stats(self) -> dict:
        with self._lock:
            return {
                "requests": self._requests,
                "cache_hits": self._cache_hits,
                "cache_hit_rate": self._cache_hits / max(self._requests, 1),
                "average_latency_ms": 1000 * self._latency_seconds / max(self._requests, 1),
                "cache_entries": len(self._cache),
            }
