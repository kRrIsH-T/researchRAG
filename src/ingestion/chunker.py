from __future__ import annotations

import uuid
from dataclasses import dataclass

from langchain.text_splitter import RecursiveCharacterTextSplitter

from src.ingestion.parser import ParsedDocument


@dataclass
class Chunk:
    chunk_id: str       # uuid4 hex, 32 chars, no dashes
    arxiv_id: str
    text: str
    char_start: int
    char_end: int
    chunk_index: int
    token_count: int


class RecursiveChunker:
    # RecursiveCharacterTextSplitter uses character length; we convert token targets
    # to approximate char counts using the ratio below.
    _CHARS_PER_TOKEN: float = 4.0

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separators: list[str] | None = None,
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        char_size = int(chunk_size * self._CHARS_PER_TOKEN)
        char_overlap = int(chunk_overlap * self._CHARS_PER_TOKEN)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=char_size,
            chunk_overlap=char_overlap,
            separators=separators or ["\n\n", "\n", ". ", " ", ""],
            length_function=len,
            add_start_index=True,  # returns Document with metadata.start_index
        )

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        lc_docs = self._splitter.create_documents(
            texts=[doc.full_text],
            metadatas=[{"arxiv_id": doc.arxiv_id}],
        )
        chunks: list[Chunk] = []
        for idx, lc_doc in enumerate(lc_docs):
            text = lc_doc.page_content
            char_start = lc_doc.metadata.get("start_index", 0)
            chunks.append(
                Chunk(
                    chunk_id=uuid.uuid4().hex,
                    arxiv_id=doc.arxiv_id,
                    text=text,
                    char_start=char_start,
                    char_end=char_start + len(text),
                    chunk_index=idx,
                    token_count=self._estimate_tokens(text),
                )
            )
        return chunks

    def _estimate_tokens(self, text: str) -> int:
        return round(len(text.split()) * 1.3)
