from __future__ import annotations

import math
import re
import statistics
import string
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from eval.loader import EvalRecord
from src.generation.citation_extractor import extract_cited_chunk_ids


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(character for character in text if character not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, reference: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if not predicted or not expected:
        return float(predicted == expected)
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(reference))


def rouge_l_f1(prediction: str, reference: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    previous = [0] * (len(expected) + 1)
    for token in predicted:
        current = [0]
        for index, expected_token in enumerate(expected, start=1):
            current.append(
                previous[index - 1] + 1
                if token == expected_token
                else max(current[-1], previous[index])
            )
        previous = current
    lcs = previous[-1]
    precision = lcs / max(len(predicted), 1)
    recall = lcs / max(len(expected), 1)
    return 2 * precision * recall / max(precision + recall, 1e-12)


@dataclass(slots=True)
class GenerationObservation:
    answer: str
    chunks: list[dict] = field(default_factory=list)
    latency_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    usage_available: bool = False
    cost_available: bool = False


def citation_metrics(
    answer: str,
    chunks: list[dict],
    support_fn: Callable[[str, str], float] | None = None,
) -> dict:
    cited_ids = extract_cited_chunk_ids(answer)
    chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks}
    valid = [chunk_id for chunk_id in cited_ids if chunk_id in chunk_map]
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", answer)
        if len(normalize_answer(sentence).split()) >= 4
    ]
    cited_sentences = [sentence for sentence in sentences if extract_cited_chunk_ids(sentence)]
    support_scores = []
    for sentence in cited_sentences:
        sentence_tokens = set(normalize_answer(sentence).split())
        for chunk_id in extract_cited_chunk_ids(sentence):
            if chunk_id not in chunk_map:
                continue
            if support_fn:
                support_scores.append(
                    max(0.0, min(1.0, support_fn(sentence, chunk_map[chunk_id].get("text", ""))))
                )
                continue
            chunk_tokens = set(normalize_answer(chunk_map[chunk_id].get("text", "")).split())
            support_scores.append(
                len(sentence_tokens & chunk_tokens) / max(len(sentence_tokens), 1)
            )
    return {
        "citation_count": len(cited_ids),
        "valid_citation_count": len(valid),
        "citation_precision": len(valid) / max(len(cited_ids), 1),
        "citation_coverage": len(cited_sentences) / max(len(sentences), 1),
        "citation_support": sum(support_scores) / max(len(support_scores), 1),
    }


def evaluate_generation(
    records: list[EvalRecord],
    generate_fn: Callable[[str, list[str]], GenerationObservation],
    semantic_similarity_fn: Callable[[str, str], float] | None = None,
) -> dict:
    rows = []
    errors = []
    for record in records:
        references = [answer for answer in record.expected_answers if answer.strip()]
        if not references:
            errors.append({"eval_id": record.eval_id, "error": "No reference answer"})
            continue
        started = time.perf_counter()
        try:
            observation = generate_fn(record.question, record.paper_ids)
        except Exception as exc:
            errors.append({"eval_id": record.eval_id, "error": str(exc)})
            continue
        if not observation.latency_seconds:
            observation.latency_seconds = time.perf_counter() - started
        f1 = max(token_f1(observation.answer, reference) for reference in references)
        exact = max(exact_match(observation.answer, reference) for reference in references)
        rouge = max(rouge_l_f1(observation.answer, reference) for reference in references)
        semantic = (
            max(semantic_similarity_fn(observation.answer, reference) for reference in references)
            if semantic_similarity_fn
            else f1
        )
        citations = citation_metrics(
            observation.answer,
            observation.chunks,
            support_fn=semantic_similarity_fn,
        )
        rows.append(
            {
                "eval_id": record.eval_id,
                "answer_f1": f1,
                "exact_match": exact,
                "rouge_l_f1": rouge,
                "semantic_similarity": semantic,
                "answer_correctness": 0.5 * f1 + 0.5 * semantic,
                "latency_seconds": observation.latency_seconds,
                "input_tokens": observation.input_tokens,
                "output_tokens": observation.output_tokens,
                "total_tokens": observation.input_tokens + observation.output_tokens,
                "cost_usd": observation.cost_usd,
                "usage_available": observation.usage_available,
                "cost_available": observation.cost_available,
                **citations,
            }
        )
    keys = (
        "answer_f1",
        "exact_match",
        "rouge_l_f1",
        "semantic_similarity",
        "answer_correctness",
        "latency_seconds",
        "citation_precision",
        "citation_coverage",
        "citation_support",
    )
    count = max(len(rows), 1)
    result = {key: round(sum(row[key] for row in rows) / count, 6) for key in keys}
    result.update(
        {
            "total_records": len(records),
            "usable_records": len(rows),
            "input_tokens": sum(row["input_tokens"] for row in rows),
            "output_tokens": sum(row["output_tokens"] for row in rows),
            "total_tokens": sum(row["total_tokens"] for row in rows),
            "cost_usd": round(sum(row["cost_usd"] for row in rows), 8),
            "usage_usable_records": sum(row["usage_available"] for row in rows),
            "cost_usable_records": sum(row["cost_available"] for row in rows),
            "latency_p50_seconds": round(
                statistics.median(row["latency_seconds"] for row in rows), 6
            ) if rows else 0.0,
            "latency_p95_seconds": round(
                sorted(row["latency_seconds"] for row in rows)[
                    min(len(rows) - 1, max(0, math.ceil(0.95 * len(rows)) - 1))
                ],
                6,
            ) if rows else 0.0,
            "skipped_records": len(records) - len(rows),
            "errors": errors,
            "per_record": rows,
        }
    )
    return result
