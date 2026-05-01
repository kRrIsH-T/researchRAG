from __future__ import annotations

import logging
from typing import ClassVar

from sentence_transformers import SentenceTransformer

from src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

# BGE asymmetric retrieval: queries need a special prefix; documents do not.
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BGEEmbedder:
    MODEL_NAME: ClassVar[str] = "BAAI/bge-base-en-v1.5"
    EMBED_DIM: ClassVar[int] = 768

    def __init__(self, device: str = "cpu", batch_size: int = 32) -> None:
        logger.info("Loading embedding model %s on %s", self.MODEL_NAME, device)
        self._model = SentenceTransformer(self.MODEL_NAME, device=device)
        self._batch_size = batch_size

    def embed_query(self, query: str) -> list[float]:
        vec = self._model.encode(
            _QUERY_PREFIX + query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]

    def embed_chunks(self, chunks: list[Chunk]) -> list[tuple[Chunk, list[float]]]:
        texts = [c.text for c in chunks]
        vecs = self.embed_documents(texts)
        return list(zip(chunks, vecs))
