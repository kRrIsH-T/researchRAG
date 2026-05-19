"""Recompute current answer/citation metrics from a prior pipeline artifact."""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.settings import settings
from eval.generation_eval import GenerationObservation, evaluate_generation
from eval.loader import EvalRecord
from src.generation.citation_extractor import extract_cited_chunk_ids
from src.ingestion.embedder import BGEEmbedder
from src.ingestion.store import PGVectorStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/eval/comprehensive_eval_results.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/historical_generation_recomputed.json"),
    )
    args = parser.parse_args()
    historical = json.loads(args.input.read_text(encoding="utf-8"))
    rows = historical["per_record"]
    records = [
        EvalRecord(
            eval_id=row["eval_id"],
            question=row["question"],
            expected_answer=row["generation"]["expected_answer"],
            paper_ids=["1706.03762"],
        )
        for row in rows
    ]
    by_question = {row["question"]: row for row in rows}
    embedder = BGEEmbedder(device=settings.embedder_device)
    store = PGVectorStore(settings.postgres_dsn)
    store.connect()
    try:
        def generate(question: str, _paper_ids: list[str]) -> GenerationObservation:
            row = by_question[question]
            answer = row["generation"]["answer"]
            chunks = store.get_chunks_by_ids(extract_cited_chunk_ids(answer))
            return GenerationObservation(
                answer=answer,
                chunks=chunks,
                latency_seconds=row["generation"]["latency_s"],
            )

        @lru_cache(maxsize=512)
        def vector(text: str) -> tuple[float, ...]:
            return tuple(embedder.embed_documents([text])[0])

        def similarity(left: str, right: str) -> float:
            return max(0.0, min(1.0, sum(a * b for a, b in zip(vector(left), vector(right)))))

        report = evaluate_generation(records, generate, similarity)
    finally:
        store.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "per_record"}, indent=2))


if __name__ == "__main__":
    main()
