-- DevGuide Supabase PostgreSQL + pgvector schema
-- Run this script in Supabase Dashboard -> SQL Editor before starting the application
-- (or to idempotently migrate an existing DevGuide database for asynchronous ingestion).

CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    content_sha256 TEXT NOT NULL UNIQUE,
    storage_path TEXT,
    chunk_count INTEGER NOT NULL CHECK (chunk_count >= 0),
    ingestion_status TEXT NOT NULL DEFAULT 'queued',
    attempt_count INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TIMESTAMPTZ,
    lease_until TIMESTAMPTZ,
    claim_token TEXT,
    processing_started_at TIMESTAMPTZ,
    failure_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Idempotent column migrations for existing databases.
-- Existing rows receive ingestion_status = 'ready' so previously indexed documents
-- remain searchable; the column default is then set to 'queued' for new uploads.
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS ingestion_status TEXT NOT NULL DEFAULT 'ready';
ALTER TABLE documents
    ALTER COLUMN ingestion_status SET DEFAULT 'queued';

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS attempt_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS next_attempt_at TIMESTAMPTZ;
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS lease_until TIMESTAMPTZ;
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS claim_token TEXT;
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS processing_started_at TIMESTAMPTZ;
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS failure_reason TEXT;
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

DO $$
DECLARE
    ingestion_status_constraint_def TEXT;
BEGIN
    SELECT pg_get_constraintdef(c.oid)
    INTO ingestion_status_constraint_def
    FROM pg_constraint c
    WHERE c.conname = 'chk_documents_ingestion_status'
      AND c.conrelid = 'public.documents'::regclass;

    IF ingestion_status_constraint_def IS NULL THEN
        ALTER TABLE public.documents
            ADD CONSTRAINT chk_documents_ingestion_status
            CHECK (ingestion_status IN ('uploading', 'queued', 'processing', 'ready', 'failed'));
    ELSIF position('''uploading''' IN ingestion_status_constraint_def) = 0 THEN
        ALTER TABLE public.documents
            DROP CONSTRAINT chk_documents_ingestion_status,
            ADD CONSTRAINT chk_documents_ingestion_status
            CHECK (ingestion_status IN ('uploading', 'queued', 'processing', 'ready', 'failed'));
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'chk_documents_attempt_count'
          AND conrelid = 'public.documents'::regclass
    ) THEN
        ALTER TABLE public.documents
            ADD CONSTRAINT chk_documents_attempt_count
            CHECK (attempt_count >= 0);
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS document_chunks (
    id TEXT PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    chunk_text TEXT NOT NULL,
    page_number INTEGER CHECK (page_number IS NULL OR page_number >= 1),
    embedding extensions.vector(1536) NOT NULL,
    CONSTRAINT uq_document_chunks_document_chunk_index UNIQUE (document_id, chunk_index)
);

ALTER TABLE public.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.document_chunks ENABLE ROW LEVEL SECURITY;

REVOKE ALL ON TABLE public.documents, public.document_chunks
FROM anon, authenticated, service_role;

CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding extensions.vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_documents_queued_due
    ON documents (next_attempt_at ASC, created_at ASC)
    WHERE ingestion_status = 'queued';

CREATE INDEX IF NOT EXISTS idx_documents_processing_lease
    ON documents (lease_until ASC)
    WHERE ingestion_status = 'processing';

CREATE INDEX IF NOT EXISTS idx_documents_uploading_updated_at
    ON public.documents (updated_at ASC, id ASC)
    WHERE ingestion_status = 'uploading';
