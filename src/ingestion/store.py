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
        self._ensure_feature_schema()
        logger.info("Connected to Postgres")

    def _ensure_feature_schema(self) -> None:
        """Apply small idempotent migrations needed by API features."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    job_id UUID PRIMARY KEY,
                    status VARCHAR(20) NOT NULL,
                    requested_ids TEXT[] NOT NULL DEFAULT '{}',
                    completed_ids TEXT[] NOT NULL DEFAULT '{}',
                    skipped_ids TEXT[] NOT NULL DEFAULT '{}',
                    failures JSONB NOT NULL DEFAULT '[]'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE TABLE IF NOT EXISTS query_feedback (
                    feedback_id UUID PRIMARY KEY,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    rating SMALLINT NOT NULL CHECK (rating BETWEEN 1 AND 5),
                    paper_ids TEXT[] NOT NULL DEFAULT '{}',
                    notes TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
        self.conn.commit()

    def close(self) -> None:
        if self._conn and not self._conn.closed:
            self._conn.close()
            logger.info("Postgres connection closed")

    def __enter__(self) -> PGVectorStore:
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
        if not chunk_ids:
            return []
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                "SELECT chunk_id, arxiv_id, text, chunk_index FROM chunks WHERE chunk_id = ANY(%s)",
                (chunk_ids,),
            )
            by_id = {row["chunk_id"]: dict(row) for row in cur.fetchall()}
            # PostgreSQL ANY() does not preserve input order. Reconstruct the
            # caller's ranking and ignore duplicate/missing IDs deterministically.
            return [by_id[cid] for cid in dict.fromkeys(chunk_ids) if cid in by_id]

    def get_neighbor_chunks(
        self,
        chunks: list[dict],
        window: int = 1,
    ) -> list[dict]:
        if not chunks or window <= 0:
            return []
        pairs = {(c.get("arxiv_id", ""), int(c.get("chunk_index", 0))) for c in chunks}
        wanted = {
            (paper, index + delta)
            for paper, index in pairs
            for delta in range(-window, window + 1)
            if delta and index + delta >= 0
        }
        if not wanted:
            return []
        paper_ids = sorted({paper for paper, _ in wanted if paper})
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT chunk_id, arxiv_id, text, chunk_index
                FROM chunks
                WHERE arxiv_id = ANY(%s)
                ORDER BY arxiv_id, chunk_index
                """,
                (paper_ids,),
            )
            return [
                dict(row)
                for row in cur.fetchall()
                if (row["arxiv_id"], int(row["chunk_index"])) in wanted
            ]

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

    # -- API feature state -------------------------------------------------

    def create_ingestion_job(
        self, job_id: str, requested_ids: list[str], skipped_ids: list[str]
    ) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingestion_jobs (job_id, status, requested_ids, skipped_ids)
                VALUES (%s, 'queued', %s, %s)
                """,
                (job_id, requested_ids, skipped_ids),
            )
        self.conn.commit()

    def update_ingestion_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        completed_id: str | None = None,
        failed_id: str | None = None,
        error: str | None = None,
    ) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ingestion_jobs SET
                    status = COALESCE(%s, status),
                    completed_ids = CASE WHEN %s IS NULL THEN completed_ids
                        ELSE array_append(completed_ids, %s) END,
                    failures = CASE WHEN %s IS NULL THEN failures ELSE failures ||
                        jsonb_build_array(jsonb_build_object('arxiv_id', %s, 'error', %s)) END,
                    updated_at = NOW()
                WHERE job_id = %s
                """,
                (status, completed_id, completed_id, failed_id, failed_id, error, job_id),
            )
        self.conn.commit()

    def get_ingestion_job(self, job_id: str) -> dict | None:
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT * FROM ingestion_jobs WHERE job_id = %s", (job_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def save_feedback(
        self,
        feedback_id: str,
        query: str,
        answer: str,
        rating: int,
        paper_ids: list[str],
        notes: str | None,
    ) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO query_feedback
                    (feedback_id, query, answer, rating, paper_ids, notes)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (feedback_id, query, answer, rating, paper_ids, notes),
            )
        self.conn.commit()

    def feedback_summary(self) -> dict:
        with self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS count, COALESCE(AVG(rating), 0) AS average_rating,
                       COUNT(*) FILTER (WHERE rating <= 2) AS low_rating_count
                FROM query_feedback
                """
            )
            return dict(cur.fetchone())
