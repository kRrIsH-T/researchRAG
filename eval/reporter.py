from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.table import Table

from eval.faithfulness_eval import evaluate_faithfulness
from eval.loader import EvalRecord, load_eval_set
from eval.retrieval_eval import evaluate_retrieval
from src.generation.claude_client import ClaudeClient


def build_summary_table(
    retrieval_metrics: dict,
    faithfulness_metrics: dict,
) -> str:
    console = Console(record=True)
    table = Table(title="ResearchPal Eval Results", show_header=True)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")

    hr = retrieval_metrics.get("hit_rate", {})
    for k, v in sorted(hr.items(), key=lambda x: int(x[0][1:])):
        table.add_row(f"Hit Rate {k}", f"{v:.4f}")

    table.add_row("MRR", f"{retrieval_metrics.get('mrr', 0):.4f}")
    table.add_row("Mean Faithfulness (1-5)", f"{faithfulness_metrics.get('mean_faithfulness', 0):.4f}")
    table.add_row("Mean Relevance (1-5)", f"{faithfulness_metrics.get('mean_relevance', 0):.4f}")
    table.add_row("N Records", str(retrieval_metrics.get("n_records", 0)))

    console.print(table)
    return console.export_text()


def export_json_report(
    retrieval_metrics: dict,
    faithfulness_metrics: dict,
    output_path: Path,
) -> None:
    combined = {**retrieval_metrics, **faithfulness_metrics}
    Path(output_path).write_text(json.dumps(combined, indent=2), encoding="utf-8")


def run_full_eval(
    eval_path: Path,
    retrieve_fn: Callable,
    generate_fn: Callable,
    claude_client: ClaudeClient,
    output_path: Path | None = None,
) -> dict:
    records: list[EvalRecord] = load_eval_set(eval_path)
    retrieval_metrics = evaluate_retrieval(records, retrieve_fn)
    faithfulness_metrics = evaluate_faithfulness(records, generate_fn, claude_client)

    summary = build_summary_table(retrieval_metrics, faithfulness_metrics)
    print(summary)

    if output_path:
        export_json_report(retrieval_metrics, faithfulness_metrics, output_path)

    return {**retrieval_metrics, **faithfulness_metrics}
