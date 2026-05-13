from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from rich.console import Console
from rich.table import Table

from eval.generation_eval import GenerationObservation, evaluate_generation
from eval.loader import EvalRecord, load_eval_set
from eval.retrieval_eval import evaluate_retrieval


def build_summary_table(retrieval: dict, generation: dict) -> str:
    console = Console(record=True)
    table = Table(title="ResearchPal evaluation", show_header=True)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")
    for metric in ("precision", "recall", "ndcg", "hit_rate"):
        for cutoff, value in retrieval.get(metric, {}).items():
            table.add_row(f"{metric.title()} {cutoff}", f"{value:.4f}")
    for metric in ("mrr", "map"):
        table.add_row(metric.upper(), f"{retrieval.get(metric, 0):.4f}")
    for metric in (
        "answer_correctness",
        "answer_f1",
        "rouge_l_f1",
        "citation_precision",
        "citation_coverage",
        "citation_support",
    ):
        table.add_row(metric.replace("_", " ").title(), f"{generation.get(metric, 0):.4f}")
    table.add_row("Generation p95 latency (s)", f"{generation.get('latency_p95_seconds', 0):.3f}")
    table.add_row("Total tokens", str(generation.get("total_tokens", 0)))
    table.add_row("Estimated cost (USD)", f"{generation.get('cost_usd', 0):.6f}")
    table.add_row("Retrieval usable / total", f"{retrieval.get('usable_records', 0)} / {retrieval.get('total_records', 0)}")
    table.add_row("Generation usable / total", f"{generation.get('usable_records', 0)} / {generation.get('total_records', 0)}")
    console.print(table)
    return console.export_text()


def export_json_report(report: dict, output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_full_eval(
    eval_path: Path,
    retrieve_fn: Callable[[str, list[str]], list[str]],
    generate_fn: Callable[[str, list[str]], GenerationObservation],
    *,
    semantic_similarity_fn: Callable[[str, str], float] | None = None,
    output_path: Path | None = None,
) -> dict:
    records: list[EvalRecord] = load_eval_set(eval_path)
    retrieval = evaluate_retrieval(records, retrieve_fn)
    generation = evaluate_generation(records, generate_fn, semantic_similarity_fn)
    report = {"retrieval": retrieval, "generation": generation}
    report["summary"] = build_summary_table(retrieval, generation)
    if output_path:
        export_json_report(report, output_path)
    return report
