from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from eval.qasper import QasperBenchmark, load_qasper_benchmark
from eval.retrieval_eval import evaluate_retrieval
from src.ingestion.embedder import BGEEmbedder
from src.retrieval.bm25_index import BM25Index
from src.retrieval.confidence import calibrate_scores, gate_by_confidence
from src.retrieval.fusion import merge_results
from src.retrieval.query_expansion import expand_query
from src.retrieval.reranker import CrossEncoderReranker


@dataclass(frozen=True)
class RetrievalParameters:
    rrf_k_constant: int
    bm25_weight: float
    dense_weight: float
    confidence_threshold: float
    candidate_multiplier: int
    query_expansion: bool


class InMemoryQasperRetriever:
    def __init__(
        self,
        benchmark: QasperBenchmark,
        embedder: BGEEmbedder,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.benchmark = benchmark
        self.embedder = embedder
        self._bm25: dict[str, BM25Index] = {}
        self._embeddings: dict[str, list[list[float]]] = {}
        self._query_vectors: dict[str, list[float]] = {}
        self._raw_cache: dict[tuple, tuple[list[dict], list[dict]]] = {}
        self.reranker = reranker
        for paper_id, chunks in benchmark.chunks_by_paper.items():
            if not chunks:
                continue
            index = BM25Index()
            index.build(chunks)
            self._bm25[paper_id] = index
            self._embeddings[paper_id] = embedder.embed_documents(
                [chunk["text"] for chunk in chunks]
            )

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        return sum(a * b for a, b in zip(left, right))

    def retrieve(
        self,
        question: str,
        paper_ids: list[str],
        parameters: RetrievalParameters,
        k: int = 10,
        use_reranker: bool = False,
    ) -> list[str]:
        if question not in self._query_vectors:
            self._query_vectors[question] = self.embedder.embed_query(question)
        query_vector = self._query_vectors[question]
        candidate_k = max(k, k * parameters.candidate_multiplier)
        lexical_query = expand_query(question) if parameters.query_expansion else question
        cache_key = (question, tuple(paper_ids), candidate_k, lexical_query)
        cached = self._raw_cache.get(cache_key)
        if cached:
            bm25_rows, dense_rows = cached
        else:
            bm25_rows = []
            dense_rows = []
            for paper_id in paper_ids:
                chunks = self.benchmark.chunks_by_paper.get(paper_id, [])
                if paper_id not in self._bm25:
                    continue
                chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks}
                lexical_rows = self._bm25[paper_id].search(lexical_query, k=candidate_k)
                for row in lexical_rows:
                    row.update(chunk_map.get(row["chunk_id"], {}))
                bm25_rows.extend(lexical_rows)
                scored = sorted(
                    zip(chunks, self._embeddings[paper_id]),
                    key=lambda item: self._cosine(query_vector, item[1]),
                    reverse=True,
                )[:candidate_k]
                dense_rows.extend(
                    {**chunk, "score": self._cosine(query_vector, vector)}
                    for chunk, vector in scored
                )
            self._raw_cache[cache_key] = (bm25_rows, dense_rows)
        fused = merge_results(
            bm25_rows,
            dense_rows,
            k_constant=parameters.rrf_k_constant,
            bm25_weight=parameters.bm25_weight,
            dense_weight=parameters.dense_weight,
        )
        calibrate_scores(
            fused,
            k_constant=parameters.rrf_k_constant,
            total_weight=parameters.bm25_weight + parameters.dense_weight,
        )
        if use_reranker and self.reranker:
            fused = self.reranker.rerank(question, fused, limit=candidate_k)
        selected = gate_by_confidence(
            fused,
            threshold=parameters.confidence_threshold,
            min_results=min(2, k),
        )[:k]
        return [row["chunk_id"] for row in selected]


def _score(metrics: dict) -> float:
    return (
        0.30 * metrics["recall"]["@5"]
        + 0.25 * metrics["ndcg"]["@10"]
        + 0.25 * metrics["map"]
        + 0.10 * metrics["precision"]["@5"]
        + 0.10 * metrics["hit_rate"]["@5"]
    )


def tune(
    retriever: InMemoryQasperRetriever,
    records,
) -> tuple[RetrievalParameters, dict, list[dict]]:
    candidates = product(
        (20, 40, 60),
        (0.75, 1.0, 1.25),
        (0.75, 1.0, 1.25),
        (0.30, 0.40, 0.50),
        (2, 3),
        (False, True),
    )
    leaderboard = []
    for values in candidates:
        parameters = RetrievalParameters(*values)
        metrics = evaluate_retrieval(
            records,
            lambda question, papers: retriever.retrieve(question, papers, parameters),
        )
        summary_metrics = {key: value for key, value in metrics.items() if key != "per_record"}
        leaderboard.append(
            {
                "parameters": asdict(parameters),
                "score": _score(summary_metrics),
                "metrics": summary_metrics,
            }
        )
    leaderboard.sort(key=lambda row: row["score"], reverse=True)
    best = RetrievalParameters(**leaderboard[0]["parameters"])
    return best, leaderboard[0]["metrics"], leaderboard[:20]


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and evaluate ResearchPal on QASPER evidence")
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmarks/qasper"))
    parser.add_argument("--train-papers", type=int, default=12)
    parser.add_argument("--dev-papers", type=int, default=12)
    parser.add_argument("--max-train-questions", type=int, default=60)
    parser.add_argument("--max-dev-questions", type=int, default=60)
    parser.add_argument("--output", type=Path, default=Path("data/eval/qasper_benchmark.json"))
    parser.add_argument("--reranker", action="store_true")
    parser.add_argument(
        "--fixed",
        action="store_true",
        help="Skip grid search and evaluate the checked-in tuned parameters",
    )
    parser.add_argument(
        "--reranker-model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    train = load_qasper_benchmark(
        args.data_dir,
        split="train",
        max_papers=args.train_papers,
        max_questions=args.max_train_questions,
    )
    dev = load_qasper_benchmark(
        args.data_dir,
        split="dev",
        max_papers=args.dev_papers,
        max_questions=args.max_dev_questions,
    )
    combined = QasperBenchmark(
        records=train.records + dev.records,
        chunks_by_paper={**train.chunks_by_paper, **dev.chunks_by_paper},
        unmatched_evidence=train.unmatched_evidence + dev.unmatched_evidence,
        total_evidence=train.total_evidence + dev.total_evidence,
    )
    embedder = BGEEmbedder()
    reranker = CrossEncoderReranker(args.reranker_model) if args.reranker else None
    retriever = InMemoryQasperRetriever(combined, embedder, reranker=reranker)
    if args.fixed:
        best = RetrievalParameters(20, 0.75, 1.0, 0.30, 3, False)
        train_metrics = evaluate_retrieval(
            train.records,
            lambda question, papers: retriever.retrieve(question, papers, best),
        )
        leaderboard = []
    else:
        best, train_metrics, leaderboard = tune(retriever, train.records)
    dev_metrics = evaluate_retrieval(
        dev.records,
        lambda question, papers: retriever.retrieve(question, papers, best),
    )
    reranked_train_metrics = None
    reranked_dev_metrics = None
    if reranker:
        reranked_train_metrics = evaluate_retrieval(
            train.records,
            lambda question, papers: retriever.retrieve(
                question, papers, best, use_reranker=True
            ),
        )
        reranked_dev_metrics = evaluate_retrieval(
            dev.records,
            lambda question, papers: retriever.retrieve(
                question, papers, best, use_reranker=True
            ),
        )
    report = {
        "dataset": "QASPER v0.3",
        "human_evidence": True,
        "train_records": len(train.records),
        "dev_records": len(dev.records),
        "train_papers": len(train.chunks_by_paper),
        "dev_papers": len(dev.chunks_by_paper),
        "evidence_match_rate": 1 - combined.unmatched_evidence / max(combined.total_evidence, 1),
        "best_parameters": asdict(best),
        "train_metrics": train_metrics,
        "held_out_dev_metrics": dev_metrics,
        "reranker_model": args.reranker_model if reranker else None,
        "reranked_train_metrics": reranked_train_metrics,
        "reranked_held_out_dev_metrics": reranked_dev_metrics,
        "leaderboard": leaderboard,
        "runtime_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
