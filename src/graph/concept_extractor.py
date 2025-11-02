from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass

from src.generation.claude_client import ClaudeClient

logger = logging.getLogger(__name__)

BATCH_EXTRACTION_PROMPT = """\
Extract knowledge graph triples from each chunk in the input. The input contains multiple
chunks delimited by a header line of the form:
===CHUNK_ID:<chunk_id>===
Followed by the chunk text.

For each chunk return a JSON object mapping chunk_id -> array_of_triples.
Each triple is an object with keys "subject", "predicate", "object".
If a chunk has no clear triples, return an empty array for that chunk.

Output ONLY one top-level JSON object. Example:
{
  "fa0a31d268e54d439003b61249978024": [
    {"subject":"Transformer","predicate":"uses","object":"self-attention"}
  ],
  "3190869b19ff438cac8e94dc577aaf10": []
}
"""

def _pick_representative_chunks(chunks: list[dict], n: int) -> list[dict]:
    """Pick n representative chunks from the list using even spacing (document coverage).
    If len(chunks) <= n, return all. Keeps original chunk objects.
    """
    if not chunks:
        return []
    if len(chunks) <= n:
        return chunks
    length = len(chunks)
    indices = [int(round(i * (length - 1) / (n - 1))) for i in range(n)]
    seen = set()
    picked = []
    for idx in indices:
        if idx < 0:
            idx = 0
        if idx >= length:
            idx = length - 1
        if idx in seen:
            # find nearest unused
            for delta in range(1, length):
                for cand in (idx - delta, idx + delta):
                    if 0 <= cand < length and cand not in seen:
                        idx = cand
                        break
                else:
                    continue
                break
        if idx not in seen:
            seen.add(idx)
            picked.append(chunks[idx])
    return picked

_TRIPLE_RE = re.compile(
    r'\{\s*"subject"\s*:\s*"(?P<subject>(?:[^"\\]|\\.)*)"\s*,'
    r'\s*"predicate"\s*:\s*"(?P<predicate>(?:[^"\\]|\\.)*)"\s*,'
    r'\s*"object"\s*:\s*"(?P<object>(?:[^"\\]|\\.)*)"\s*\}',
    re.DOTALL,
)
_CHUNK_KEY_RE = re.compile(r'"(?P<cid>[0-9a-fA-F]{32})"\s*:')


def _salvage_triples(raw: str) -> dict:
    """Recover triples from a possibly truncated/malformed JSON response.

    Gemini and Claude occasionally return JSON that is cut off mid-object (when
    max_tokens is hit) or has a stray delimiter. Rather than dropping the whole
    batch, we regex out every complete {subject,predicate,object} object and
    attribute it to the nearest preceding chunk_id key.
    """
    # Locate chunk_id keys and their positions so we can bucket triples by chunk.
    key_positions = [(m.start(), m.group("cid")) for m in _CHUNK_KEY_RE.finditer(raw)]

    result: dict[str, list[dict]] = {}
    for m in _TRIPLE_RE.finditer(raw):
        triple = {
            "subject": m.group("subject"),
            "predicate": m.group("predicate"),
            "object": m.group("object"),
        }
        # find the closest chunk_id key that appears before this triple
        cid = ""
        for pos, key in key_positions:
            if pos < m.start():
                cid = key
            else:
                break
        result.setdefault(cid, []).append(triple)
    return result


def _batch_call_extract(chunks_batch: list[dict], claude_client: "ClaudeClient") -> dict:
    """Send a single LLM request for a batch of chunks.
    Returns a dict mapping chunk_id -> list[triple-dicts].
    """
    if not chunks_batch:
        return {}
    parts = []
    for c in chunks_batch:
        cid = c.get("chunk_id", "") or ""
        text = c.get("text", "").strip()
        parts.append(f"===CHUNK_ID:{cid}===\n{text}\n")
    combined = "\n".join(parts)
    messages = [{"role": "user", "content": f"Chunks:\n{combined}"}]
    try:
        raw = claude_client.generate(messages, system=BATCH_EXTRACTION_PROMPT, temperature=0.0)
    except Exception as exc:
        logger.warning("Batch triple extraction LLM call failed: %s", exc)
        return {}

    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start == -1:
        logger.warning("Batch extractor returned non-JSON response.")
        return {}

    # First try a clean parse; on any malformation, fall back to regex salvage.
    if end > start:
        try:
            data = json.loads(raw[start:end])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    salvaged = _salvage_triples(raw)
    if salvaged:
        logger.info("Salvaged %d chunk(s) of triples from malformed JSON.",
                    len(salvaged))
    else:
        logger.warning("Batch extractor JSON unparseable and unsalvageable.")
    return salvaged

@dataclass
class Triple:
    subject: str
    predicate: str
    obj: str
    chunk_id: str
    arxiv_id: str

def extract_triples_from_paper(
    arxiv_id: str,
    chunks: list[dict],
    claude_client: "ClaudeClient",
    max_chunks: int = 20,
    batch_size: int = 5,
    reps_per_batch: int = 3,
) -> list[Triple]:
    """
    New batched extractor:
    - limits to `max_chunks` chunks from `chunks`
    - for each batch of up to `batch_size` chunks, selects `reps_per_batch` representative chunks
      (evenly spaced) and sends them in a single LLM call.
    - merges returned triples into a flat list of Triple objects.
    """
    selected = chunks[:max_chunks]
    all_triples: list[Triple] = []

    # split selected chunks into groups of batch_size (to preserve locality)
    groups = [selected[i : i + batch_size] for i in range(0, len(selected), batch_size)]

    for i, group in enumerate(groups):
        if i > 0:
            time.sleep(7)  # stay under 10 req/min free-tier limit
        reps = _pick_representative_chunks(group, min(reps_per_batch, len(group)))
        batch_result = _batch_call_extract(reps, claude_client)
        # batch_result is expected to be {chunk_id: [ {subject,predicate,object}, ... ], ...}
        for cid, triples_list in batch_result.items():
            if not isinstance(triples_list, list):
                continue
            # find matching chunk to extract arxiv_id
            chunk_obj = next((c for c in reps if c.get("chunk_id") == cid), None)
            arxiv = chunk_obj.get("arxiv_id") if chunk_obj else ""
            for item in triples_list:
                if all(k in item for k in ("subject", "predicate", "object")):
                    all_triples.append(
                        Triple(
                            subject=str(item["subject"]).strip(),
                            predicate=str(item["predicate"]).strip(),
                            obj=str(item["object"]).strip(),
                            chunk_id=cid,
                            arxiv_id=arxiv,
                        )
                    )
    logger.info("Extracted %d triples from paper %s (%d chunks -> %d groups)", len(all_triples), arxiv_id, len(selected), len(groups))
    return all_triples
