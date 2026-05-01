from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._index: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._corpus_texts: list[str] = []
        self._arxiv_ids: list[str] = []

    def _tokenize(self, text: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())
        normalized = []
        for token in tokens:
            token = token.replace("_", "-")
            if len(token) > 4 and token.endswith("ies"):
                token = token[:-3] + "y"
            elif len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
                token = token[:-1]
            normalized.append(token)
        return normalized

    def build(self, chunks: list[dict]) -> None:
        self._chunk_ids = [c["chunk_id"] for c in chunks]
        self._corpus_texts = [c["text"] for c in chunks]
        self._arxiv_ids = [c.get("arxiv_id", "") for c in chunks]
        tokenized = [self._tokenize(t) for t in self._corpus_texts]
        self._index = BM25Okapi(tokenized, k1=self._k1, b=self._b)
        logger.info("BM25 index built with %d documents", len(chunks))

    def search(self, query: str, k: int = 20, arxiv_ids: list[str] | None = None) -> list[dict]:
        if not self.is_built():
            return []
        tokens = self._tokenize(query)
        scores = self._index.get_scores(tokens)
        allowed = set(arxiv_ids) if arxiv_ids else None
        ranked = sorted(
            zip(self._chunk_ids, self._arxiv_ids, scores),
            key=lambda x: x[2],
            reverse=True,
        )
        results = []
        for cid, aid, s in ranked:
            # rank-bm25 may assign a negative IDF to terms present in most of a
            # small corpus. A negative score can still represent a lexical hit;
            # zero is the actual no-match signal.
            if s == 0:
                continue
            if allowed is not None and aid not in allowed:
                continue
            results.append({"chunk_id": cid, "arxiv_id": aid, "score": float(s)})
            if len(results) >= k:
                break
        return results

    def add_chunks(self, new_chunks: list[dict]) -> None:
        all_chunks = [
            {"chunk_id": cid, "text": t, "arxiv_id": aid}
            for cid, t, aid in zip(self._chunk_ids, self._corpus_texts, self._arxiv_ids)
        ] + new_chunks
        self.build(all_chunks)

    def is_built(self) -> bool:
        return self._index is not None and len(self._chunk_ids) > 0

    def serialize(self, path: Path) -> None:
        state = {
            "index": self._index,
            "chunk_ids": self._chunk_ids,
            "corpus_texts": self._corpus_texts,
            "arxiv_ids": self._arxiv_ids,
            "k1": self._k1,
            "b": self._b,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info("BM25 index serialized to %s", path)

    def deserialize(self, path: Path) -> None:
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._index = state["index"]
        self._chunk_ids = state["chunk_ids"]
        self._corpus_texts = state["corpus_texts"]
        self._arxiv_ids = state.get("arxiv_ids", [""] * len(state["chunk_ids"]))
        self._k1 = state["k1"]
        self._b = state["b"]
        logger.info("BM25 index loaded from %s (%d docs)", path, len(self._chunk_ids))
