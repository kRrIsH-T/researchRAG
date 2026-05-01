from __future__ import annotations

import logging
import math

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str, weight: float = 0.65, device: str = "cpu") -> None:
        from sentence_transformers import CrossEncoder

        logger.info("Loading reranker %s on %s", model_name, device)
        self._model = CrossEncoder(model_name, device=device)
        self._weight = min(max(weight, 0.0), 1.0)
        self._score_cache: dict[tuple[str, str], float] = {}

    def rerank(self, query: str, rows: list[dict], limit: int | None = None) -> list[dict]:
        if not rows:
            return rows
        missing = [
            row
            for row in rows
            if (query, row.get("chunk_id", row.get("text", ""))) not in self._score_cache
        ]
        if missing:
            scores = self._model.predict([(query, row.get("text", "")) for row in missing])
            for row, score in zip(missing, scores):
                value = float(score)
                probability = (
                    value if 0.0 <= value <= 1.0 else 1.0 / (1.0 + math.exp(-value))
                )
                key = (query, row.get("chunk_id", row.get("text", "")))
                self._score_cache[key] = probability
        for row in rows:
            key = (query, row.get("chunk_id", row.get("text", "")))
            probability = self._score_cache[key]
            row["reranker_score"] = probability
            row["fusion_confidence"] = float(row.get("rrf_score", 0.0))
            row["retrieval_score"] = (
                self._weight * probability
                + (1.0 - self._weight) * row["fusion_confidence"]
            )
        ranked = sorted(rows, key=lambda row: row["retrieval_score"], reverse=True)
        return ranked[:limit] if limit else ranked
