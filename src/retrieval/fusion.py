from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    k_constant: int = 60,
    id_field: str = "chunk_id",
    weights: list[float] | None = None,
    source_names: list[str] | None = None,
) -> list[dict]:
    """Standard RRF: score(d) = sum_over_lists( 1 / (k_constant + rank) ).

    Each inner list must be sorted by relevance descending (rank 1 = index 0).
    Returns merged list sorted by rrf_score descending. Each entry preserves all
    fields from the first-seen occurrence of that document plus 'rrf_score'.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, dict] = {}

    weights = weights or [1.0] * len(result_lists)
    source_names = source_names or [f"source_{i}" for i in range(len(result_lists))]
    if len(weights) != len(result_lists) or len(source_names) != len(result_lists):
        raise ValueError("weights and source_names must match result_lists")
    source_hits: dict[str, list[str]] = {}
    source_ranks: dict[str, dict[str, int]] = {}

    for result_list, weight, source_name in zip(result_lists, weights, source_names):
        for rank, item in enumerate(result_list, start=1):
            doc_id = item[id_field]
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k_constant + rank)
            source_hits.setdefault(doc_id, []).append(source_name)
            source_ranks.setdefault(doc_id, {})[source_name] = rank
            if doc_id not in first_seen:
                first_seen[doc_id] = item

    merged = []
    for doc_id, rrf_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        entry = dict(first_seen[doc_id])
        entry["rrf_score"] = rrf_score
        entry["retrieval_sources"] = source_hits.get(doc_id, [])
        entry["source_ranks"] = source_ranks.get(doc_id, {})
        merged.append(entry)

    logger.debug("RRF merged %d unique results from %d lists", len(merged), len(result_lists))
    return merged


def merge_results(
    bm25_results: list[dict],
    dense_results: list[dict],
    k_constant: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> list[dict]:
    return reciprocal_rank_fusion(
        [bm25_results, dense_results],
        k_constant=k_constant,
        weights=[bm25_weight, dense_weight],
        source_names=["bm25", "dense"],
    )
