from __future__ import annotations

from typing import Callable

from eval.loader import EvalRecord


def hit_rate_at_k(
    retrieved_ids: list[str],
    expected_ids: list[str],
    k: int,
) -> float:
    top_k = set(retrieved_ids[:k])
    return 1.0 if top_k & set(expected_ids) else 0.0


def mean_reciprocal_rank(
    retrieved_ids: list[str],
    expected_ids: list[str],
) -> float:
    expected_set = set(expected_ids)
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in expected_set:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    records: list[EvalRecord],
    retrieve_fn: Callable[[str, list[str]], list[str]],
    k_values: list[int] = (1, 3, 5, 10),
) -> dict:
    hr_accum: dict[int, float] = {k: 0.0 for k in k_values}
    mrr_accum = 0.0
    usable = 0

    for rec in records:
        if not rec.expected_chunk_ids:
            continue
        retrieved = retrieve_fn(rec.question, rec.paper_ids)
        for k in k_values:
            hr_accum[k] += hit_rate_at_k(retrieved, rec.expected_chunk_ids, k)
        mrr_accum += mean_reciprocal_rank(retrieved, rec.expected_chunk_ids)
        usable += 1

    n = max(usable, 1)
    return {
        "hit_rate": {f"@{k}": round(hr_accum[k] / n, 4) for k in k_values},
        "mrr": round(mrr_accum / n, 4),
        "n_records": len(records),
    }
