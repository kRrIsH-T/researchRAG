from __future__ import annotations

import re
from dataclasses import dataclass

from src.generation.citation_extractor import Citation, format_references

_CITE_PATTERN = re.compile(r"\[CITE:[a-f0-9]{32}\]")


@dataclass
class RAGResponse:
    answer: str
    citations: list[Citation]
    references: str
    chunks_used: list[dict]
    model: str
    tokens_used: int | None


def format_response(
    raw_answer: str,
    citations: list[Citation],
    chunks_used: list[dict],
    tokens_used: int | None = None,
) -> RAGResponse:
    from src.generation.claude_client import ClaudeClient

    # Build citation number map: chunk_id → [N]
    cite_map: dict[str, str] = {c.chunk_id: f"[{i}]" for i, c in enumerate(citations, start=1)}

    def _replace_cite(match: re.Match) -> str:
        cid = match.group(0)[6:-1]  # strip [CITE: and ]
        return cite_map.get(cid, "")

    answer = _CITE_PATTERN.sub(_replace_cite, raw_answer).strip()
    references = format_references(citations)

    return RAGResponse(
        answer=answer,
        citations=citations,
        references=references,
        chunks_used=chunks_used,
        model=ClaudeClient.MODEL,
        tokens_used=tokens_used,
    )
