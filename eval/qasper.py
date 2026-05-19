from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from eval.loader import EvalRecord

QASPER_TRAIN_DEV_URL = (
    "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
)


def download_qasper(target_dir: Path) -> Path:
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    archive = target_dir / "qasper-train-dev-v0.3.tgz"
    if not archive.exists():
        urllib.request.urlretrieve(QASPER_TRAIN_DEV_URL, archive)
    with tarfile.open(archive, "r:gz") as bundle:
        root = target_dir.resolve()
        for member in bundle.getmembers():
            destination = (target_dir / member.name).resolve()
            if root not in destination.parents and destination != root:
                raise ValueError(f"Unsafe path in QASPER archive: {member.name}")
        bundle.extractall(target_dir, filter="data")
    return target_dir


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _chunk_id(paper_id: str, section_index: int, paragraph_index: int) -> str:
    raw = f"qasper:{paper_id}:{section_index}:{paragraph_index}"
    return hashlib.md5(raw.encode("utf-8"), usedforsecurity=False).hexdigest()


@dataclass(slots=True)
class QasperBenchmark:
    records: list[EvalRecord]
    chunks_by_paper: dict[str, list[dict]]
    unmatched_evidence: int = 0
    total_evidence: int = 0


def _answer_text(answer: dict) -> str:
    if answer.get("unanswerable"):
        return "Unanswerable"
    spans = [span.strip() for span in answer.get("extractive_spans", []) if span.strip()]
    if spans:
        return ", ".join(spans)
    free_form = answer.get("free_form_answer", "").strip()
    if free_form:
        return free_form
    yes_no = answer.get("yes_no")
    if yes_no is not None:
        return "Yes" if yes_no else "No"
    return ""


def load_qasper_benchmark(
    data_dir: Path,
    *,
    split: str = "dev",
    max_papers: int | None = None,
    max_questions: int | None = None,
    text_only: bool = True,
) -> QasperBenchmark:
    data_dir = download_qasper(data_dir)
    path = data_dir / f"qasper-{split}-v0.3.json"
    documents = json.loads(path.read_text(encoding="utf-8"))
    records: list[EvalRecord] = []
    chunks_by_paper: dict[str, list[dict]] = {}
    unmatched = 0
    total_evidence = 0

    for paper_number, (paper_id, document) in enumerate(documents.items()):
        if max_papers is not None and paper_number >= max_papers:
            break
        chunks = []
        evidence_lookup: dict[str, list[str]] = {}
        for section_index, section in enumerate(document.get("full_text", [])):
            for paragraph_index, paragraph in enumerate(section.get("paragraphs", [])):
                text = _normalize(paragraph)
                chunk_id = _chunk_id(paper_id, section_index, paragraph_index)
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "arxiv_id": paper_id,
                        "paper_id": paper_id,
                        "section_name": section.get("section_name", ""),
                        "chunk_index": len(chunks),
                        "text": text,
                    }
                )
                evidence_lookup.setdefault(text, []).append(chunk_id)
        chunks_by_paper[paper_id] = chunks

        for qa in document.get("qas", []):
            relevant_scores: dict[str, float] = {}
            references = []
            evidence_texts = []
            has_float_evidence = False
            for annotation in qa.get("answers", []):
                answer = annotation.get("answer", {})
                reference = _answer_text(answer)
                if reference and reference != "Unanswerable":
                    references.append(reference)
                for evidence in answer.get("evidence", []):
                    total_evidence += 1
                    if evidence.startswith("FLOAT SELECTED"):
                        has_float_evidence = True
                        continue
                    normalized = _normalize(evidence)
                    matches = evidence_lookup.get(normalized, [])
                    if not matches:
                        unmatched += 1
                        continue
                    evidence_texts.append(normalized)
                    for chunk_id in matches:
                        relevant_scores[chunk_id] = relevant_scores.get(chunk_id, 0.0) + 1.0
            if text_only and has_float_evidence and not relevant_scores:
                continue
            if not relevant_scores or not references:
                continue
            records.append(
                EvalRecord(
                    eval_id=qa["question_id"],
                    question=qa["question"],
                    expected_answer=references[0],
                    expected_answers=list(dict.fromkeys(references)),
                    paper_ids=[paper_id],
                    expected_chunk_ids=list(relevant_scores),
                    relevant_chunk_scores=relevant_scores,
                    evidence_texts=list(dict.fromkeys(evidence_texts)),
                    answerable=True,
                    category="qasper",
                    notes=f"QASPER {split}; {document.get('title', '')}",
                )
            )
            if max_questions is not None and len(records) >= max_questions:
                return QasperBenchmark(records, chunks_by_paper, unmatched, total_evidence)

    return QasperBenchmark(records, chunks_by_paper, unmatched, total_evidence)


def export_eval_jsonl(benchmark: QasperBenchmark, output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in benchmark.records:
            handle.write(
                json.dumps(
                    {
                        "eval_id": record.eval_id,
                        "question": record.question,
                        "expected_answer": record.expected_answer,
                        "expected_answers": record.expected_answers,
                        "paper_ids": record.paper_ids,
                        "expected_chunk_ids": record.expected_chunk_ids,
                        "relevant_chunk_scores": record.relevant_chunk_scores,
                        "evidence_texts": record.evidence_texts,
                        "answerable": record.answerable,
                        "category": record.category,
                        "notes": record.notes,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export human-labelled QASPER evidence")
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmarks/qasper"))
    parser.add_argument("--split", choices=("train", "dev"), default="dev")
    parser.add_argument("--max-papers", type=int)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--output", type=Path, default=Path("data/eval/qasper_dev_human.jsonl"))
    args = parser.parse_args()
    benchmark = load_qasper_benchmark(
        args.data_dir,
        split=args.split,
        max_papers=args.max_papers,
        max_questions=args.max_questions,
    )
    export_eval_jsonl(benchmark, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "records": len(benchmark.records),
                "papers": len(benchmark.chunks_by_paper),
                "evidence_match_rate": 1
                - benchmark.unmatched_evidence / max(benchmark.total_evidence, 1),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
