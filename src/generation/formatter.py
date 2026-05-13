from __future__ import annotations

import re
from dataclasses import dataclass

from src.generation.citation_extractor import Citation, format_references

_CITE_PATTERN = re.compile(r"\[CITE:([^\]]+)\]")
_CHUNK_ID_PATTERN = re.compile(r"[a-f0-9]{32}")


@dataclass
class RAGResponse:
    answer: str
    citations: list[Citation]
    references: str
    chunks_used: list[dict]
    model: str
    tokens_used: int | None
    provider: str | None = None
    cost_usd: float | None = None
    usage: dict | None = None


def format_response(
    raw_answer: str,
    citations: list[Citation],
    chunks_used: list[dict],
    tokens_used: int | None = None,
    model: str | None = None,
    provider: str | None = None,
    cost_usd: float | None = None,
    usage: dict | None = None,
) -> RAGResponse:
    # Build citation number map: chunk_id → [N]
    cite_map: dict[str, str] = {c.chunk_id: f"[{i}]" for i, c in enumerate(citations, start=1)}

    def _replace_cite(match: re.Match) -> str:
        labels = [
            cite_map[chunk_id]
            for chunk_id in _CHUNK_ID_PATTERN.findall(match.group(1))
            if chunk_id in cite_map
        ]
        return "".join(dict.fromkeys(labels))

    answer = _CITE_PATTERN.sub(_replace_cite, raw_answer).strip()
    references = format_references(citations)

    return RAGResponse(
        answer=answer,
        citations=citations,
        references=references,
        chunks_used=chunks_used,
        model=model or "unknown",
        tokens_used=tokens_used,
        provider=provider,
        cost_usd=cost_usd,
        usage=usage,
    )
