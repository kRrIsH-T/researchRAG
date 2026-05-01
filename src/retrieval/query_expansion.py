from __future__ import annotations

import re

_EXPANSIONS = {
    "rag": "retrieval augmented generation",
    "llm": "large language model",
    "nlp": "natural language processing",
    "qa": "question answering",
    "rrf": "reciprocal rank fusion",
    "rnn": "recurrent neural network",
    "cnn": "convolutional neural network",
    "mrr": "mean reciprocal rank",
    "ndcg": "normalized discounted cumulative gain",
}


def expand_query(query: str) -> str:
    tokens = set(re.findall(r"\b[a-zA-Z][a-zA-Z0-9-]*\b", query.lower()))
    additions = [_EXPANSIONS[token] for token in sorted(tokens) if token in _EXPANSIONS]
    hyphen_variants = [token.replace("-", " ") for token in tokens if "-" in token]
    suffix = " ".join(dict.fromkeys(additions + hyphen_variants))
    return f"{query} {suffix}".strip() if suffix else query
