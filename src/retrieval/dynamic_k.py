from __future__ import annotations

import re

_COMPARISON_KEYWORDS = frozenset(
    ["vs", "versus", "compare", "comparison", "difference", "between", "contrast", "unlike"]
)
_COMPLEX_QUESTION_WORDS = frozenset(["why", "how", "explain", "describe", "analyze", "analyse"])
_SIMPLE_QUESTION_WORDS = frozenset(["what", "who", "when", "where", "which", "is", "are", "does"])


def estimate_query_complexity(query: str) -> float:
    tokens = re.findall(r"\b\w+\b", query.lower())
    if not tokens:
        return 0.0

    # Factor 1: token count (longer queries tend to be more complex)
    token_score = min(len(tokens) / 30.0, 1.0)

    # Factor 2: comparison / multi-entity keywords
    comparison_score = 1.0 if any(t in _COMPARISON_KEYWORDS for t in tokens) else 0.0

    # Factor 3: question type (why/how > what/who)
    question_score = 0.0
    if tokens[0] in _COMPLEX_QUESTION_WORDS:
        question_score = 0.8
    elif tokens[0] in _SIMPLE_QUESTION_WORDS:
        question_score = 0.2

    # Weighted average
    complexity = 0.4 * token_score + 0.35 * comparison_score + 0.25 * question_score
    return min(complexity, 1.0)


def select_k(
    query: str,
    k_min: int = 5,
    k_max: int = 20,
    base_k: int = 10,
) -> int:
    complexity = estimate_query_complexity(query)
    k = base_k + round(complexity * (k_max - base_k))
    return max(k_min, min(k_max, k))
