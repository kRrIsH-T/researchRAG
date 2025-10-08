from __future__ import annotations

import logging
from typing import Any

import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector

from src.ingestion.chunker import Chunk
from src.ingestion.fetcher import ArxivPaper

logger = logging.getLogger(__name__)


class PGVectorStore:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._conn: psycopg2.extensions.connection | None = None

    def connect(self) -> None:
        self._conn = psycopg2.connect(self._dsn)
        register_vector(self._conn)
        logger.info("Connected to Postgres")

    def close(self) -> None:
        if self._conn and not self._conn.closed:
            self._conn.close()
            logger.info("Postgres connection closed")

    def __enter__(self) -> "PGVectorStore":
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        if self._conn:
            self._conn.commit()
        self.close()

    @property
    def conn(self) -> psycopg2.extensions.connection:
        if self._conn is None or self._conn.closed:
            raise RuntimeError("Not connected. Call connect() first.")
        return self._conn

    # ── papers ────────────────────────────────────────────────────────────────

    def upsert_paper(self, paper: ArxivPaper) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO papers (arxiv_id, title, authors, abstract, published, categories)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (arxiv_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    authors = EXCLUDED.authors,
                    abstract = EXCLUDED.abstract,
                    published = EXCLUDED.published,
                    categories = EXCLUDED.categories,
                    updated_at = NOW()
                """,
                (
                    paper.arxiv_id,
                    paper.title,
                    paper.authors,
                    paper.abstract,
                    paper.published,
                    paper.categories,
                ),
            )
        self.conn.commit()

    def paper_exists(self, arxiv_id: str) -> bool:
        with self.conn.cursor() as cur:
            cur.execute("SELECT 1 FROM papers WHERE arxiv_id = %s", (arxiv_id,))
            return cur.fetchone() is not None

    def get_paper_metadata(self, arxiv_id: str) -> dict | None:
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT * FROM papers WHERE arxiv_id = %s", (arxiv_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    # ── chunks ────────────────────────────────────────────────────────────────

    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        rows = [
            (c.chunk_id, c.arxiv_id, c.text, c.char_start, c.char_end, c.chunk_index, c.token_count)
            for c in chunks
        ]
        with self.conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO chunks (chunk_id, arxiv_id, text, char_start, char_end, chunk_index, token_count)
                VALUES %s
                ON CONFLICT (chunk_id) DO NOTHING
                """,
                rows,
            )
        self.conn.commit()

    def get_all_chunks(self, arxiv_id: str | None = None) -> list[dict]:
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            if arxiv_id:
                cur.execute(
                    "SELECT chunk_id, arxiv_id, text, chunk_index FROM chunks WHERE arxiv_id = %s ORDER BY chunk_index",
                    (arxiv_id,),
                )
            else:
                cur.execute(
                    "SELECT chunk_id, arxiv_id, text, chunk_index FROM chunks ORDER BY arxiv_id, chunk_index"
                )
            return [dict(r) for r in cur.fetchall()]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[dict]:
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                "SELECT chunk_id, arxiv_id, text, chunk_index FROM chunks WHERE chunk_id = ANY(%s)",
                (chunk_ids,),
            )
            return [dict(r) for r in cur.fetchall()]

    # ── embeddings ────────────────────────────────────────────────────────────

    def upsert_embeddings(self, chunk_vectors: list[tuple[Chunk, list[float]]]) -> None:
        import numpy as np

        rows = [(c.chunk_id, np.array(vec)) for c, vec in chunk_vectors]
        with self.conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO embeddings (chunk_id, embedding)
                VALUES %s
                ON CONFLICT (chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding
                """,
                rows,
            )
        self.conn.commit()

    def search_by_embedding(
        self,
        query_vector: list[float],
        k: int = 20,
        arxiv_ids: list[str] | None = None,
    ) -> list[dict]:
        import numpy as np

        qv = np.array(query_vector)
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            if arxiv_ids:
                cur.execute(
                    """
                    SELECT c.chunk_id, c.arxiv_id, c.text, c.chunk_index,
                           1 - (e.embedding <=> %s) AS score
                    FROM embeddings e
                    JOIN chunks c USING (chunk_id)
                    WHERE c.arxiv_id = ANY(%s)
                    ORDER BY e.embedding <=> %s
                    LIMIT %s
                    """,
                    (qv, arxiv_ids, qv, k),
                )
            else:
                cur.execute(
                    """
                    SELECT c.chunk_id, c.arxiv_id, c.text, c.chunk_index,
                           1 - (e.embedding <=> %s) AS score
                    FROM embeddings e
                    JOIN chunks c USING (chunk_id)
                    ORDER BY e.embedding <=> %s
                    LIMIT %s
                    """,
                    (qv, qv, k),
                )
            return [dict(r) for r in cur.fetchall()]
