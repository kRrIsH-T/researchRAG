from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def normalise_scores(results: list[dict], score_field: str = "rrf_score") -> list[dict]:
    if not results:
        return results
    scores = [r[score_field] for r in results]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        for r in results:
            r[score_field] = 1.0
        return results
    for r in results:
        r[score_field] = (r[score_field] - lo) / (hi - lo)
    return results


def gate_by_confidence(
    results: list[dict],
    threshold: float = 0.45,
    score_field: str = "rrf_score",
    min_results: int = 2,
) -> list[dict]:
    filtered = [r for r in results if r.get(score_field, 0.0) >= threshold]
    if len(filtered) < min_results:
        logger.warning(
            "Confidence gate filtered to %d results (below min_results=%d); keeping top %d",
            len(filtered),
            min_results,
            min_results,
        )
        return results[:min_results]
    logger.debug("Confidence gate: %d → %d results (threshold=%.2f)", len(results), len(filtered), threshold)
    return filtered
