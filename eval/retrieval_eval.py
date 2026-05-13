from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable

from eval.loader import EvalRecord


def _relevant_set(expected_ids: list[str]) -> set[str]:
    return set(expected_ids)


def precision_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    relevant = _relevant_set(expected_ids)
    return sum(chunk_id in relevant for chunk_id in retrieved_ids[:k]) / max(k, 1)


def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    relevant = _relevant_set(expected_ids)
    if not relevant:
        return 0.0
    return len(set(retrieved_ids[:k]) & relevant) / len(relevant)


def hit_rate_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    return float(bool(set(retrieved_ids[:k]) & _relevant_set(expected_ids)))


def mean_reciprocal_rank(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    relevant = _relevant_set(expected_ids)
    return next(
        (1.0 / rank for rank, chunk_id in enumerate(retrieved_ids, start=1) if chunk_id in relevant),
        0.0,
    )


def average_precision(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    relevant = _relevant_set(expected_ids)
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    seen: set[str] = set()
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant and chunk_id not in seen:
            hits += 1
            seen.add(chunk_id)
            total += hits / rank
    return total / len(relevant)


def ndcg_at_k(
    retrieved_ids: list[str],
    expected_ids: list[str],
    k: int,
    relevance_scores: dict[str, float] | None = None,
) -> float:
    grades = relevance_scores or {chunk_id: 1.0 for chunk_id in expected_ids}

    def dcg(values: list[float]) -> float:
        return sum((2**value - 1) / math.log2(rank + 2) for rank, value in enumerate(values))

    actual = [float(grades.get(chunk_id, 0.0)) for chunk_id in retrieved_ids[:k]]
    ideal = sorted((float(value) for value in grades.values()), reverse=True)[:k]
    ideal_score = dcg(ideal)
    return dcg(actual) / ideal_score if ideal_score else 0.0


def evaluate_retrieval(
    records: list[EvalRecord],
    retrieve_fn: Callable[[str, list[str]], list[str]],
    k_values: list[int] | tuple[int, ...] = (1, 3, 5, 10),
) -> dict:
    accum = {
        metric: {k: 0.0 for k in k_values}
        for metric in ("hit_rate", "precision", "recall", "ndcg")
    }
    mrr_total = 0.0
    ap_total = 0.0
    usable = 0
    per_record = []
    latencies = []

    for record in records:
        expected = record.expected_chunk_ids or []
        if not expected:
            continue
        started = time.perf_counter()
        retrieved = retrieve_fn(record.question, record.paper_ids)
        latency = time.perf_counter() - started
        latencies.append(latency)
        row = {
            "eval_id": record.eval_id,
            "retrieved_count": len(retrieved),
            "latency_seconds": round(latency, 6),
        }
        for k in k_values:
            values = {
                "hit_rate": hit_rate_at_k(retrieved, expected, k),
                "precision": precision_at_k(retrieved, expected, k),
                "recall": recall_at_k(retrieved, expected, k),
                "ndcg": ndcg_at_k(retrieved, expected, k, record.relevant_chunk_scores),
            }
            for metric, value in values.items():
                accum[metric][k] += value
                row[f"{metric}@{k}"] = round(value, 6)
        row["mrr"] = mean_reciprocal_rank(retrieved, expected)
        row["average_precision"] = average_precision(retrieved, expected)
        mrr_total += row["mrr"]
        ap_total += row["average_precision"]
        per_record.append(row)
        usable += 1

    denominator = max(usable, 1)
    return {
        metric: {f"@{k}": round(values[k] / denominator, 6) for k in k_values}
        for metric, values in accum.items()
    } | {
        "mrr": round(mrr_total / denominator, 6),
        "map": round(ap_total / denominator, 6),
        "total_records": len(records),
        "usable_records": usable,
        "skipped_records": len(records) - usable,
        "latency_mean_seconds": round(sum(latencies) / max(len(latencies), 1), 6),
        "latency_p50_seconds": round(statistics.median(latencies), 6) if latencies else 0.0,
        "latency_p95_seconds": round(
            sorted(latencies)[min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)],
            6,
        ) if latencies else 0.0,
        "per_record": per_record,
    }
