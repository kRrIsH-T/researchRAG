from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_AVG_CHARS_PER_TOKEN = 4.0


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def deduplicate_chunks(chunks: list[dict], sim_threshold: float = 0.92) -> list[dict]:
    kept: list[dict] = []
    for chunk in chunks:
        duplicate = False
        for existing in kept:
            if _jaccard(chunk["text"], existing["text"]) >= sim_threshold:
                # Keep the higher-scored one
                if chunk.get("rrf_score", 0.0) > existing.get("rrf_score", 0.0):
                    kept.remove(existing)
                    kept.append(chunk)
                duplicate = True
                break
        if not duplicate:
            kept.append(chunk)
    return kept


def order_chunks(chunks: list[dict]) -> list[dict]:
    # Retrieval order carries relevance information (fusion and optional reranking).
    # Keep it whenever the retriever supplied explicit ranks.
    if chunks and all("retrieval_rank" in chunk for chunk in chunks):
        return sorted(chunks, key=lambda chunk: chunk["retrieval_rank"])
    # Determine the best rank position for each arxiv_id
    paper_best_rank: dict[str, int] = {}
    for rank, chunk in enumerate(chunks):
        aid = chunk.get("arxiv_id", "")
        if aid not in paper_best_rank:
            paper_best_rank[aid] = rank

    return sorted(
        chunks,
        key=lambda c: (
            paper_best_rank.get(c.get("arxiv_id", ""), 9999),
            c.get("chunk_index", 0),
        ),
    )


def truncate_to_token_budget(
    chunks: list[dict],
    max_tokens: int = 6000,
    avg_chars_per_token: float = _AVG_CHARS_PER_TOKEN,
) -> list[dict]:
    max_chars = int(max_tokens * avg_chars_per_token)
    total = 0
    result = []
    for chunk in chunks:
        length = len(chunk.get("text", ""))
        if total + length > max_chars:
            break
        result.append(chunk)
        total += length
    return result


def assemble_context(
    chunks: list[dict],
    max_tokens: int = 6000,
) -> tuple[list[dict], str]:
    deduped = deduplicate_chunks(chunks)
    ordered = order_chunks(deduped)
    final = truncate_to_token_budget(ordered, max_tokens=max_tokens)

    parts = []
    for c in final:
        parts.append(
            f'<chunk id="{c["chunk_id"]}" paper="{c.get("arxiv_id", "")}" idx="{c.get("chunk_index", 0)}">\n'
            f'{c["text"]}\n'
            f"</chunk>"
        )

    context_str = "\n\n".join(parts)
    logger.debug("Context assembled: %d chunks, ~%d chars", len(final), len(context_str))
    return final, context_str
