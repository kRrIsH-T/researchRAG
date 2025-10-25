from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class EvalLoadError(Exception):
    pass


@dataclass
class EvalRecord:
    eval_id: str
    question: str
    expected_answer: str
    paper_ids: list[str]
    expected_chunk_ids: list[str] | None = field(default=None)
    difficulty: str | None = None
    category: str | None = None
    notes: str | None = None


_REQUIRED_FIELDS = {"eval_id", "question", "expected_answer", "paper_ids"}


def validate_record(record: dict) -> None:
    missing = _REQUIRED_FIELDS - record.keys()
    if missing:
        raise EvalLoadError(f"Missing required fields: {missing}")


def load_eval_set(path: Path) -> list[EvalRecord]:
    path = Path(path)
    records: list[EvalRecord] = []
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvalLoadError(f"Invalid JSON on line {line_num}: {exc}") from exc
            try:
                validate_record(data)
            except EvalLoadError as exc:
                raise EvalLoadError(f"Line {line_num}: {exc}") from exc
            records.append(
                EvalRecord(
                    eval_id=data["eval_id"],
                    question=data["question"],
                    expected_answer=data["expected_answer"],
                    paper_ids=data["paper_ids"],
                    expected_chunk_ids=data.get("expected_chunk_ids"),
                    difficulty=data.get("difficulty"),
                    category=data.get("category"),
                    notes=data.get("notes"),
                )
            )
    return records
