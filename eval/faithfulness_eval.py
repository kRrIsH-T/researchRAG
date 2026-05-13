from __future__ import annotations

import json
import logging
from collections.abc import Callable

from eval.loader import EvalRecord
from src.generation.claude_client import ClaudeClient

logger = logging.getLogger(__name__)

FAITHFULNESS_JUDGE_PROMPT = """\
You are an expert judge evaluating the quality of an AI-generated answer.

Score the answer on two criteria:

1. FAITHFULNESS (1-5): Does the answer contain only information supported by the provided context?
   1 = Heavily fabricated / contradicts context
   3 = Partially supported, some unsupported claims
   5 = Fully supported by context, no fabrications

2. RELEVANCE (1-5): Does the answer actually address the question asked?
   1 = Completely off-topic
   3 = Partially answers the question
   5 = Fully and precisely answers the question

Output ONLY valid JSON in this exact format:
{"faithfulness": <int 1-5>, "relevance": <int 1-5>, "explanation": "<one sentence>"}
"""


def score_faithfulness(
    question: str,
    answer: str,
    context: str,
    claude_client: ClaudeClient,
) -> tuple[float, str]:
    prompt = (
        f"Question: {question}\n\n"
        f"Context:\n{context}\n\n"
        f"Answer:\n{answer}"
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        raw = claude_client.generate(messages, system=FAITHFULNESS_JUDGE_PROMPT, temperature=0.0)
        start = raw.find("{")
        end = raw.rfind("}") + 1
        data = json.loads(raw[start:end])
        return float(data["faithfulness"]), data.get("explanation", "")
    except Exception as exc:
        logger.warning("Faithfulness scoring failed: %s", exc)
        return 3.0, "Scoring failed"


def score_answer_relevance(
    question: str,
    answer: str,
    claude_client: ClaudeClient,
) -> tuple[float, str]:
    prompt = f"Question: {question}\n\nAnswer:\n{answer}"
    messages = [{"role": "user", "content": prompt}]
    try:
        raw = claude_client.generate(messages, system=FAITHFULNESS_JUDGE_PROMPT, temperature=0.0)
        start = raw.find("{")
        end = raw.rfind("}") + 1
        data = json.loads(raw[start:end])
        return float(data["relevance"]), data.get("explanation", "")
    except Exception as exc:
        logger.warning("Relevance scoring failed: %s", exc)
        return 3.0, "Scoring failed"


def evaluate_faithfulness(
    records: list[EvalRecord],
    generate_fn: Callable[[str, list[str]], tuple[str, str]],
    claude_client: ClaudeClient,
) -> dict:
    faith_scores: list[float] = []
    rel_scores: list[float] = []
    per_record: list[dict] = []

    for rec in records:
        answer, context = generate_fn(rec.question, rec.paper_ids)
        faith, faith_exp = score_faithfulness(rec.question, answer, context, claude_client)
        rel, rel_exp = score_answer_relevance(rec.question, answer, claude_client)
        faith_scores.append(faith)
        rel_scores.append(rel)
        per_record.append({
            "eval_id": rec.eval_id,
            "faithfulness": faith,
            "relevance": rel,
            "faith_explanation": faith_exp,
            "rel_explanation": rel_exp,
        })

    n = max(len(faith_scores), 1)
    return {
        "mean_faithfulness": round(sum(faith_scores) / n, 4),
        "mean_relevance": round(sum(rel_scores) / n, 4),
        "per_record": per_record,
    }
