from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    k_constant: int = 60,
    id_field: str = "chunk_id",
) -> list[dict]:
    """Standard RRF: score(d) = sum_over_lists( 1 / (k_constant + rank) ).

    Each inner list must be sorted by relevance descending (rank 1 = index 0).
    Returns merged list sorted by rrf_score descending. Each entry preserves all
    fields from the first-seen occurrence of that document plus 'rrf_score'.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, dict] = {}

    for result_list in result_lists:
        for rank, item in enumerate(result_list, start=1):
            doc_id = item[id_field]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_constant + rank)
            if doc_id not in first_seen:
                first_seen[doc_id] = item

    merged = []
    for doc_id, rrf_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        entry = dict(first_seen[doc_id])
        entry["rrf_score"] = rrf_score
        merged.append(entry)

    logger.debug("RRF merged %d unique results from %d lists", len(merged), len(result_lists))
    return merged


def merge_results(
    bm25_results: list[dict],
    dense_results: list[dict],
    k_constant: int = 60,
) -> list[dict]:
    return reciprocal_rank_fusion([bm25_results, dense_results], k_constant=k_constant)
