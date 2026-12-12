-- Step 1: Parent-Child Schema for Axis Mutual Fund RAG
-- Run inside the `axis_mf_rag` database in pgAdmin.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS parent_chunks (
    id              BIGSERIAL PRIMARY KEY,
    source_file     TEXT NOT NULL,
    doc_type        TEXT NOT NULL CHECK (doc_type IN ('SID', 'FACTSHEET')),
    scheme_name     TEXT NOT NULL,
    page_number     INT NOT NULL,
    section_title   TEXT,
    content         TEXT NOT NULL,
    file_hash       TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS child_chunks (
    id                  BIGSERIAL PRIMARY KEY,
    parent_id           BIGINT NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
    doc_type            TEXT NOT NULL CHECK (doc_type IN ('SID', 'FACTSHEET')),
    scheme_name         TEXT NOT NULL,
    page_number         INT NOT NULL,
    chunk_index         INT NOT NULL,
    contextual_content  TEXT NOT NULL,
    embedding           vector(768) NOT NULL,
    fts_vector          tsvector GENERATED ALWAYS AS (to_tsvector('english', contextual_content)) STORED,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Parent lookup & idempotent ingestion indexes
CREATE INDEX IF NOT EXISTS idx_parent_source_hash
    ON parent_chunks (source_file, file_hash);

CREATE INDEX IF NOT EXISTS idx_parent_doc_scheme
    ON parent_chunks (doc_type, scheme_name);

-- Child relational & foreign key indexes
CREATE INDEX IF NOT EXISTS idx_child_parent_id
    ON child_chunks (parent_id);

CREATE INDEX IF NOT EXISTS idx_child_doc_scheme
    ON child_chunks (doc_type, scheme_name);

-- Full-Text Search GIN index
CREATE INDEX IF NOT EXISTS idx_child_fts_gin
    ON child_chunks USING gin (fts_vector);

-- HNSW Cosine Distance index for 768-dim nomic-embed-text vectors
CREATE INDEX IF NOT EXISTS idx_child_embedding_hnsw
    ON child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
