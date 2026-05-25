CREATE EXTENSION IF NOT EXISTS vector;

-- papers table
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id        VARCHAR(20)     PRIMARY KEY,
    title           TEXT            NOT NULL,
    authors         TEXT[]          NOT NULL,
    abstract        TEXT            NOT NULL,
    published       TIMESTAMPTZ     NOT NULL,
    categories      TEXT[]          NOT NULL,
    ingested_at     TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_papers_published ON papers (published DESC);

-- chunks table
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        CHAR(32)        PRIMARY KEY,
    arxiv_id        VARCHAR(20)     NOT NULL REFERENCES papers(arxiv_id) ON DELETE CASCADE,
    text            TEXT            NOT NULL,
    char_start      INTEGER         NOT NULL,
    char_end        INTEGER         NOT NULL,
    chunk_index     SMALLINT        NOT NULL,
    token_count     SMALLINT        NOT NULL,
    created_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_arxiv_id ON chunks (arxiv_id);
CREATE INDEX IF NOT EXISTS idx_chunks_arxiv_index ON chunks (arxiv_id, chunk_index);

-- embeddings table
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id        CHAR(32)        PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    embedding       VECTOR(768)     NOT NULL,
    created_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW()
);

-- HNSW is preferred over IVFFlat: no training step required, supports incremental inserts,
-- and achieves better recall at equivalent latency for corpora under 1M vectors.
CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw
    ON embeddings
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- BM25 warm-restart serialization (index itself is in-memory at runtime)
CREATE TABLE IF NOT EXISTS bm25_cache (
    id              SERIAL          PRIMARY KEY,
    serialized_at   TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    pickle_bytes    BYTEA           NOT NULL
);

-- Convenience view: chunks joined with paper metadata
CREATE OR REPLACE VIEW chunks_with_metadata AS
SELECT
    c.chunk_id,
    c.arxiv_id,
    c.text,
    c.chunk_index,
    c.token_count,
    p.title,
    p.authors,
    p.published
FROM chunks c
JOIN papers p USING (arxiv_id);

-- Durable background job state and human feedback for evaluation/learning loops.
CREATE TABLE IF NOT EXISTS ingestion_jobs (
    job_id          UUID PRIMARY KEY,
    status          VARCHAR(20) NOT NULL,
    requested_ids   TEXT[] NOT NULL DEFAULT '{}',
    completed_ids   TEXT[] NOT NULL DEFAULT '{}',
    skipped_ids     TEXT[] NOT NULL DEFAULT '{}',
    failures        JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS query_feedback (
    feedback_id     UUID PRIMARY KEY,
    query           TEXT NOT NULL,
    answer          TEXT NOT NULL,
    rating          SMALLINT NOT NULL CHECK (rating BETWEEN 1 AND 5),
    paper_ids       TEXT[] NOT NULL DEFAULT '{}',
    notes           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
