from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from src.generation.claude_client import ClaudeClient

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """\
Extract knowledge graph triples from the scientific text below.

A triple is: (subject, predicate, object) where:
- subject and object are named concepts, methods, models, or entities (2-5 words max each)
- predicate is a short relation verb phrase (e.g. "uses", "extends", "proposes", "outperforms",
  "is based on", "replaces", "achieves", "applies to")

Output ONLY a JSON array of objects with keys "subject", "predicate", "object".
Extract 3-8 triples. If no clear triples exist, return an empty array [].

Example output:
[
  {"subject": "Transformer", "predicate": "uses", "object": "self-attention mechanism"},
  {"subject": "self-attention", "predicate": "replaces", "object": "recurrent layers"}
]
"""


@dataclass
class Triple:
    subject: str
    predicate: str
    obj: str
    chunk_id: str
    arxiv_id: str


def extract_triples_from_chunk(
    chunk: dict,
    claude_client: ClaudeClient,
) -> list[Triple]:
    text = chunk.get("text", "").strip()
    if not text:
        return []

    messages = [{"role": "user", "content": f"Text:\n{text}"}]
    try:
        raw = claude_client.generate(messages, system=EXTRACTION_PROMPT, temperature=0.0)
        # Extract JSON array from response (may have surrounding prose)
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end == 0:
            return []
        data = json.loads(raw[start:end])
        triples = []
        for item in data:
            if all(k in item for k in ("subject", "predicate", "object")):
                triples.append(
                    Triple(
                        subject=str(item["subject"]).strip(),
                        predicate=str(item["predicate"]).strip(),
                        obj=str(item["object"]).strip(),
                        chunk_id=chunk.get("chunk_id", ""),
                        arxiv_id=chunk.get("arxiv_id", ""),
                    )
                )
        return triples
    except Exception as exc:
        logger.warning("Triple extraction failed for chunk %s: %s", chunk.get("chunk_id"), exc)
        return []


def extract_triples_from_paper(
    arxiv_id: str,
    chunks: list[dict],
    claude_client: ClaudeClient,
    max_chunks: int = 20,
) -> list[Triple]:
    selected = chunks[:max_chunks]
    all_triples: list[Triple] = []
    for chunk in selected:
        triples = extract_triples_from_chunk(chunk, claude_client)
        all_triples.extend(triples)
    logger.info("Extracted %d triples from paper %s (%d chunks)", len(all_triples), arxiv_id, len(selected))
    return all_triples
