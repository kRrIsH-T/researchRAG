from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

_CITE_BLOCK_PATTERN = re.compile(r"\[CITE:([^\]]+)\]")
_CHUNK_ID_PATTERN = re.compile(r"[a-f0-9]{32}")


@dataclass
class Citation:
    chunk_id: str
    arxiv_id: str
    title: str
    authors: list[str]
    published: datetime
    chunk_index: int


def extract_cited_chunk_ids(response_text: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for block in _CITE_BLOCK_PATTERN.finditer(response_text):
        for match in _CHUNK_ID_PATTERN.finditer(block.group(1)):
            cid = match.group(0)
            if cid not in seen:
                seen.add(cid)
                ordered.append(cid)
    return ordered


def resolve_citations(
    chunk_ids: list[str],
    chunks: list[dict],
    papers: dict[str, dict],
) -> list[Citation]:
    chunk_map = {c["chunk_id"]: c for c in chunks}
    seen: set[str] = set()
    citations: list[Citation] = []
    for cid in chunk_ids:
        if cid not in chunk_map or cid in seen:
            continue
        seen.add(cid)
        c = chunk_map[cid]
        aid = c.get("arxiv_id", "")
        paper = papers.get(aid, {})
        pub = paper.get("published")
        if isinstance(pub, str):
            pub = datetime.fromisoformat(pub)
        citations.append(
            Citation(
                chunk_id=cid,
                arxiv_id=aid,
                title=paper.get("title", aid),
                authors=paper.get("authors", []),
                published=pub or datetime(1970, 1, 1),
                chunk_index=c.get("chunk_index", 0),
            )
        )
    return citations


def format_references(citations: list[Citation]) -> str:
    lines = []
    for i, c in enumerate(citations, start=1):
        year = c.published.year if c.published else "n.d."
        authors = ", ".join(c.authors[:3])
        if len(c.authors) > 3:
            authors += " et al."
        lines.append(f"[{i}] {authors} ({year}). {c.title}. arXiv:{c.arxiv_id}")
    return "\n".join(lines)
