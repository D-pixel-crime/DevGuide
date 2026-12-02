"""PostgreSQL + pgvector document and chunk repository for DevGuide."""

import math
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Optional

import psycopg
import psycopg.errors
from pgvector import Vector

from app.core.config import Settings
from app.core.logging import get_logger
from app.db.postgres import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseError,
    DatabaseStorageError,
    PostgresDatabase,
)
from app.models.chunk import (
    ChunkRecord,
    ChunkValidationError,
    VectorSearchResult,
    format_chunk_id,
)
from app.models.document import Document

logger = get_logger("app.db.repository")


_DOCUMENT_COLUMNS = """
    id::text AS id,
    filename,
    file_type,
    content_sha256,
    storage_path,
    chunk_count,
    ingestion_status,
    attempt_count,
    next_attempt_at,
    lease_until,
    claim_token,
    processing_started_at,
    failure_reason,
    created_at,
    updated_at
""".strip()

INSERT_UPLOADING_DOCUMENT_SQL = f"""
INSERT INTO documents (
    id,
    filename,
    file_type,
    content_sha256,
    storage_path,
    chunk_count,
    ingestion_status,
    attempt_count,
    created_at,
    updated_at
)
VALUES (%s, %s, %s, %s, %s, 0, 'uploading', 0, NOW(), NOW())
RETURNING {_DOCUMENT_COLUMNS};
""".strip()

COMPLETE_DOCUMENT_UPLOAD_SQL = f"""
UPDATE documents
SET
    ingestion_status = 'queued',
    attempt_count = 0,
    next_attempt_at = NOW(),
    updated_at = NOW()
WHERE id = %s
  AND ingestion_status = 'uploading'
RETURNING {_DOCUMENT_COLUMNS};
""".strip()

RENEW_UPLOAD_RESERVATION_SQL = """
UPDATE documents
SET updated_at = NOW()
WHERE id = %s
  AND ingestion_status = 'uploading'
RETURNING id::text AS id;
""".strip()

DELETE_UPLOADING_RESERVATION_SQL = """
DELETE FROM documents
WHERE id = %s
  AND ingestion_status = 'uploading'
RETURNING id::text AS id;
""".strip()

LIST_STALE_UPLOADING_DOCUMENTS_SQL = f"""
SELECT {_DOCUMENT_COLUMNS}
FROM documents
WHERE ingestion_status = 'uploading'
  AND updated_at <= NOW() - (%s * INTERVAL '1 second')
ORDER BY updated_at ASC, id ASC
LIMIT %s;
""".strip()

RECOVER_STALE_UPLOADING_TO_QUEUED_SQL = f"""
UPDATE documents
SET
    ingestion_status = 'queued',
    attempt_count = 0,
    next_attempt_at = NOW(),
    updated_at = NOW()
WHERE id = %s
  AND ingestion_status = 'uploading'
  AND updated_at <= NOW() - (%s * INTERVAL '1 second')
RETURNING {_DOCUMENT_COLUMNS};
""".strip()

DELETE_STALE_UPLOADING_DOCUMENT_SQL = """
DELETE FROM documents
WHERE id = %s
  AND ingestion_status = 'uploading'
  AND updated_at <= NOW() - (%s * INTERVAL '1 second')
RETURNING id::text AS id;
""".strip()

INSERT_CHUNK_SQL = """
INSERT INTO document_chunks (id, document_id, chunk_index, chunk_text, page_number, embedding)
VALUES (%s, %s, %s, %s, %s, %s);
""".strip()

DELETE_CHUNKS_BY_DOCUMENT_SQL = """
DELETE FROM document_chunks WHERE document_id = %s;
""".strip()

LIST_DOCUMENTS_SQL = f"""
SELECT {_DOCUMENT_COLUMNS}
FROM documents
ORDER BY created_at DESC, id ASC;
""".strip()

GET_DOCUMENT_SQL = f"""
SELECT {_DOCUMENT_COLUMNS}
FROM documents
WHERE id = %s;
""".strip()

GET_DOCUMENT_FOR_UPDATE_SQL = """
SELECT id::text AS id, ingestion_status, claim_token
FROM documents
WHERE id = %s
FOR UPDATE;
""".strip()

GET_DOCUMENT_BY_SHA256_SQL = f"""
SELECT {_DOCUMENT_COLUMNS}
FROM documents
WHERE content_sha256 = %s;
""".strip()

COUNT_CHUNKS_BY_DOCUMENT_SQL = """
SELECT COUNT(*) AS chunk_total FROM document_chunks WHERE document_id = %s;
""".strip()

DELETE_DOCUMENT_SQL = """
DELETE FROM documents WHERE id = %s RETURNING id::text AS id, storage_path;
""".strip()

RETRY_DOCUMENT_SQL = f"""
UPDATE documents
SET
    ingestion_status = 'queued',
    attempt_count = 0,
    next_attempt_at = NOW(),
    lease_until = NULL,
    claim_token = NULL,
    processing_started_at = NULL,
    failure_reason = NULL,
    chunk_count = 0,
    updated_at = NOW()
WHERE id = %s
  AND ingestion_status = 'failed'
RETURNING {_DOCUMENT_COLUMNS};
""".strip()

FAIL_EXPIRED_EXHAUSTED_JOBS_SQL = """
UPDATE documents
SET
    ingestion_status = 'failed',
    failure_reason = COALESCE(NULLIF(failure_reason, ''), 'Processing lease expired after maximum retry attempts'),
    claim_token = NULL,
    lease_until = NULL,
    next_attempt_at = NULL,
    processing_started_at = NULL,
    updated_at = NOW()
WHERE ingestion_status = 'processing'
  AND lease_until IS NOT NULL
  AND lease_until <= NOW()
  AND attempt_count >= %s;
""".strip()

CLAIM_INGESTION_JOBS_SQL = f"""
WITH candidates AS (
    SELECT id
    FROM documents
    WHERE (
        (
            ingestion_status = 'queued'
            AND (next_attempt_at IS NULL OR next_attempt_at <= NOW())
        )
        OR (
            ingestion_status = 'processing'
            AND lease_until IS NOT NULL
            AND lease_until <= NOW()
        )
    )
      AND attempt_count < %s
    ORDER BY
        CASE WHEN ingestion_status = 'processing' THEN 0 ELSE 1 END ASC,
        COALESCE(next_attempt_at, created_at) ASC,
        created_at ASC
    LIMIT %s
    FOR UPDATE SKIP LOCKED
)
UPDATE documents AS d
SET
    ingestion_status = 'processing',
    attempt_count = d.attempt_count + 1,
    claim_token = gen_random_uuid()::text,
    lease_until = NOW() + (%s * INTERVAL '1 second'),
    processing_started_at = NOW(),
    next_attempt_at = NULL,
    updated_at = NOW()
FROM candidates
WHERE d.id = candidates.id
RETURNING
    d.id::text AS id,
    d.filename,
    d.file_type,
    d.content_sha256,
    d.storage_path,
    d.chunk_count,
    d.ingestion_status,
    d.attempt_count,
    d.next_attempt_at,
    d.lease_until,
    d.claim_token,
    d.processing_started_at,
    d.failure_reason,
    d.created_at,
    d.updated_at;
""".strip()

RENEW_DOCUMENT_LEASE_SQL = """
UPDATE documents
SET
    lease_until = NOW() + (%s * INTERVAL '1 second'),
    updated_at = NOW()
WHERE id = %s
  AND ingestion_status = 'processing'
  AND claim_token = %s
RETURNING id::text AS id;
""".strip()

RELEASE_CLAIMED_JOB_SQL = """
UPDATE documents
SET
    ingestion_status = 'queued',
    attempt_count = GREATEST(0, attempt_count - 1),
    next_attempt_at = NOW(),
    lease_until = NULL,
    claim_token = NULL,
    processing_started_at = NULL,
    updated_at = NOW()
WHERE id = %s
  AND ingestion_status = 'processing'
  AND claim_token = %s
RETURNING id::text AS id;
""".strip()

COMPLETE_DOCUMENT_INGESTION_SQL = f"""
UPDATE documents
SET
    chunk_count = %s,
    ingestion_status = 'ready',
    claim_token = NULL,
    lease_until = NULL,
    next_attempt_at = NULL,
    processing_started_at = NULL,
    failure_reason = NULL,
    updated_at = NOW()
WHERE id = %s
  AND ingestion_status = 'processing'
  AND claim_token = %s
RETURNING {_DOCUMENT_COLUMNS};
""".strip()

SCHEDULE_DOCUMENT_RETRY_SQL = f"""
UPDATE documents
SET
    ingestion_status = 'queued',
    next_attempt_at = NOW() + (%s * INTERVAL '1 second'),
    lease_until = NULL,
    claim_token = NULL,
    processing_started_at = NULL,
    failure_reason = %s,
    updated_at = NOW()
WHERE id = %s
  AND ingestion_status = 'processing'
  AND claim_token = %s
RETURNING {_DOCUMENT_COLUMNS};
""".strip()

MARK_DOCUMENT_FAILED_SQL = f"""
UPDATE documents
SET
    ingestion_status = 'failed',
    next_attempt_at = NULL,
    lease_until = NULL,
    claim_token = NULL,
    processing_started_at = NULL,
    failure_reason = %s,
    updated_at = NOW()
WHERE id = %s
  AND ingestion_status = 'processing'
  AND claim_token = %s
RETURNING {_DOCUMENT_COLUMNS};
""".strip()

SEARCH_SIMILAR_CHUNKS_SQL = """
SELECT
    c.id,
    c.document_id,
    c.chunk_index,
    c.chunk_text,
    c.filename,
    c.file_type,
    c.page_number,
    c.distance
FROM (
    SELECT
        dc.id,
        dc.document_id::text AS document_id,
        dc.chunk_index,
        dc.chunk_text,
        d.filename,
        d.file_type,
        dc.page_number,
        (dc.embedding <=> %s) AS distance
    FROM document_chunks dc
    JOIN documents d ON d.id = dc.document_id
    WHERE d.ingestion_status = 'ready'
    ORDER BY dc.embedding <=> %s
    LIMIT %s
) c
ORDER BY c.distance ASC;
""".strip()

SEARCH_SIMILAR_CHUNKS_FILTERED_SQL = """
SELECT
    c.id,
    c.document_id,
    c.chunk_index,
    c.chunk_text,
    c.filename,
    c.file_type,
    c.page_number,
    c.distance
FROM (
    SELECT
        dc.id,
        dc.document_id::text AS document_id,
        dc.chunk_index,
        dc.chunk_text,
        d.filename,
        d.file_type,
        dc.page_number,
        (dc.embedding <=> %s) AS distance
    FROM document_chunks dc
    JOIN documents d ON d.id = dc.document_id
    WHERE d.ingestion_status = 'ready'
    ORDER BY dc.embedding <=> %s
    LIMIT %s
) c
WHERE c.distance <= %s
ORDER BY c.distance ASC;
""".strip()


class DocumentRepositoryError(Exception):
    """Base exception for document repository domain errors."""


class DocumentNotFoundError(DocumentRepositoryError):
    """Raised when a requested document does not exist."""


class DuplicateDocumentError(DocumentRepositoryError):
    """Raised when a document with duplicate content_sha256 is inserted."""


class DocumentStateConflictError(DocumentRepositoryError):
    """Raised when a document state transition is invalid for its current status."""


class StaleClaimError(DocumentRepositoryError):
    """Raised when a worker claim_token is stale, missing, or no longer processing."""


def _validate_uuid(val: str | uuid.UUID) -> str:
    """Validate and return normalized canonical lowercase UUID string."""
    if isinstance(val, uuid.UUID):
        return str(val)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Document ID must be a non-empty string or UUID, got {val!r}")
    try:
        parsed = uuid.UUID(val.strip())
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid UUID: {val!r}") from exc
    return str(parsed)


def _format_created_at(value: Any) -> str:
    """Normalize PostgreSQL TIMESTAMPTZ or ISO string to YYYY-MM-DDTHH:MM:SSZ."""
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(value)


def _format_optional_timestamp(value: Any) -> Optional[str]:
    """Normalize optional PostgreSQL TIMESTAMPTZ or ISO string to UTC ISO string."""
    if value is None:
        return None
    return _format_created_at(value)


def _row_to_document(row: dict[str, Any]) -> Document:
    """Map a PostgreSQL row dict to a Document domain model."""
    status = str(row.get("ingestion_status") or "ready")
    raw_chunk_count = int(row["chunk_count"])
    effective_chunk_count = (
        0 if status in ("uploading", "queued", "processing") else raw_chunk_count
    )
    return Document(
        id=str(row["id"]),
        filename=row["filename"],
        file_type=row["file_type"],
        content_sha256=row["content_sha256"],
        chunk_count=effective_chunk_count,
        created_at=_format_created_at(row["created_at"]),
        storage_path=row.get("storage_path"),
        ingestion_status=status,
        attempt_count=int(row.get("attempt_count") or 0),
        next_attempt_at=_format_optional_timestamp(row.get("next_attempt_at")),
        lease_until=_format_optional_timestamp(row.get("lease_until")),
        claim_token=row.get("claim_token"),
        processing_started_at=_format_optional_timestamp(row.get("processing_started_at")),
        failure_reason=row.get("failure_reason"),
        updated_at=_format_optional_timestamp(row.get("updated_at")),
    )


def _validate_vector(vector: Sequence[float], label: str = "query_vector") -> list[float]:
    """Validate a dense float vector contains finite numeric values."""
    if vector is None or not isinstance(vector, (list, tuple)) or len(vector) == 0:
        raise ChunkValidationError(f"{label} must be a non-empty sequence of numbers")

    float_vector: list[float] = []
    for elem_idx, val in enumerate(vector):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise ChunkValidationError(
                f"{label} element {elem_idx} is not a finite number"
            )
        float_vector.append(float(val))
    return float_vector


def _validate_chunk_records(
    chunks: Sequence[ChunkRecord],
    expected_document_id: str,
) -> list[tuple[str, str, int, str, Optional[int], Vector]]:
    """Validate chunk records and build parameterized insert tuples."""
    if not chunks:
        return []

    expected_dim: Optional[int] = None
    seen_ids: set[str] = set()
    rows: list[tuple[str, str, int, str, Optional[int], Vector]] = []

    for idx, chunk in enumerate(chunks):
        if not isinstance(chunk, ChunkRecord):
            raise ChunkValidationError(
                f"Item at index {idx} must be a ChunkRecord, got {type(chunk).__name__}"
            )

        if not chunk.document_id or not isinstance(chunk.document_id, str) or not chunk.document_id.strip():
            raise ChunkValidationError(
                f"Chunk at index {idx} has invalid document_id: must be non-empty string"
            )
        if _validate_uuid(chunk.document_id) != expected_document_id:
            raise ChunkValidationError(
                f"Chunk at index {idx} document_id does not match parent document_id"
            )

        if isinstance(chunk.chunk_index, bool) or not isinstance(chunk.chunk_index, int) or chunk.chunk_index < 0:
            raise ChunkValidationError(
                f"Chunk at index {idx} has invalid chunk_index: must be non-negative integer, got {chunk.chunk_index}"
            )

        if not chunk.text or not isinstance(chunk.text, str) or not chunk.text.strip():
            raise ChunkValidationError(
                f"Chunk at index {idx} has invalid text: must be non-empty string"
            )

        if chunk.page_number is not None:
            if isinstance(chunk.page_number, bool) or not isinstance(chunk.page_number, int) or chunk.page_number < 1:
                raise ChunkValidationError(
                    f"Chunk at index {idx} has invalid page_number: must be positive int or None, got {chunk.page_number}"
                )

        float_vector = _validate_vector(chunk.embedding, label=f"Chunk at index {idx} embedding")
        if expected_dim is None:
            expected_dim = len(float_vector)
        elif len(float_vector) != expected_dim:
            raise ChunkValidationError(
                f"Chunk at index {idx} has vector dimension {len(float_vector)}, expected {expected_dim}"
            )

        derived_id = format_chunk_id(expected_document_id, chunk.chunk_index)
        if chunk.id is not None and chunk.id != derived_id:
            raise ChunkValidationError(
                f"Chunk at index {idx} has mismatched explicit id '{chunk.id}', expected '{derived_id}'"
            )

        if derived_id in seen_ids:
            raise ChunkValidationError("Duplicate chunk IDs detected in write batch")
        seen_ids.add(derived_id)

        rows.append(
            (
                derived_id,
                expected_document_id,
                chunk.chunk_index,
                chunk.text,
                chunk.page_number,
                Vector(float_vector),
            )
        )

    return rows


def _is_content_sha256_unique_violation(exc: psycopg.errors.UniqueViolation) -> bool:
    """Return True only if UniqueViolation targeted the content_sha256 unique constraint."""
    diag = getattr(exc, "diag", None)
    constraint_name = getattr(diag, "constraint_name", None) or ""
    if constraint_name:
        return "content_sha256" in constraint_name and "pkey" not in constraint_name
    err_msg = str(exc).lower()
    return "content_sha256" in err_msg and "documents_pkey" not in err_msg


class DocumentRepository:
    """Repository for managing documents and pgvector chunks in PostgreSQL."""

    def __init__(
        self,
        db: Optional[PostgresDatabase] = None,
        db_url: Optional[str] = None,
        max_size: Optional[int] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self._db = (
            db
            if db is not None
            else PostgresDatabase(db_url=db_url, max_size=max_size, settings=settings)
        )

    @property
    def db(self) -> PostgresDatabase:
        """Underlying PostgreSQL database pool manager."""
        return self._db

    def _execute_bool_tx(
        self,
        sql: str,
        params: tuple[Any, ...],
        error_log_label: str,
        error_message: str,
    ) -> bool:
        """Execute a single conditional mutation returning an id row and report whether 1 row matched."""
        try:
            with self._db.transaction() as conn:
                row = conn.execute(sql, params).fetchone()
                return row is not None
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to %s: %s", error_log_label, type(exc).__name__)
            raise DatabaseStorageError(error_message) from exc

    def _execute_doc_tx(
        self,
        sql: str,
        params: tuple[Any, ...],
        error_log_label: str,
        error_message: str,
    ) -> Optional[Document]:
        """Execute a single conditional mutation returning a document row or None."""
        try:
            with self._db.transaction() as conn:
                row = conn.execute(sql, params).fetchone()
                return _row_to_document(row) if row is not None else None
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to %s: %s", error_log_label, type(exc).__name__)
            raise DatabaseStorageError(error_message) from exc

    def create_uploading_document(
        self,
        filename: str,
        file_type: str,
        content_sha256: str,
        document_id: str | uuid.UUID | None = None,
        storage_path: Optional[str] = None,
    ) -> Document:
        """Insert a durable 'uploading' reservation row before contacting Supabase Storage."""
        final_id = str(uuid.uuid4()) if document_id is None else _validate_uuid(document_id)
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            with self._db.transaction() as conn:
                row = conn.execute(
                    INSERT_UPLOADING_DOCUMENT_SQL,
                    (
                        final_id,
                        filename,
                        file_type,
                        content_sha256,
                        storage_path,
                    ),
                ).fetchone()
        except psycopg.errors.UniqueViolation as exc:
            if _is_content_sha256_unique_violation(exc):
                raise DuplicateDocumentError(
                    f"Document with content_sha256 '{content_sha256}' already exists"
                ) from exc
            logger.error("PostgreSQL unique constraint violation: %s", type(exc).__name__)
            raise DatabaseStorageError("PostgreSQL constraint violation") from exc
        except (DatabaseConfigurationError, DatabaseConnectionError, DatabaseStorageError):
            raise
        except psycopg.Error as exc:
            logger.error("Failed to create uploading document reservation: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to persist uploading document reservation") from exc

        if row is not None:
            return _row_to_document(row)

        return Document(
            id=final_id,
            filename=filename,
            file_type=file_type,
            content_sha256=content_sha256,
            chunk_count=0,
            created_at=now_str,
            storage_path=storage_path,
            ingestion_status="uploading",
            attempt_count=0,
            updated_at=now_str,
        )

    def mark_upload_queued(self, document_id: str | uuid.UUID) -> Optional[Document]:
        """Conditionally transition an 'uploading' reservation to 'queued'.

        Returns the updated Document, or None if the record no longer exists or
        is no longer in 'uploading' state.
        """
        doc_id = _validate_uuid(document_id)
        return self._execute_doc_tx(
            COMPLETE_DOCUMENT_UPLOAD_SQL,
            (doc_id,),
            "transition uploading document to queued",
            "Failed to transition uploading document to queued",
        )

    def renew_upload_reservation(self, document_id: str | uuid.UUID) -> bool:
        """Conditionally refresh updated_at = NOW() while the document is still 'uploading'."""
        doc_id = _validate_uuid(document_id)
        return self._execute_bool_tx(
            RENEW_UPLOAD_RESERVATION_SQL,
            (doc_id,),
            "renew uploading reservation",
            "Failed to renew uploading reservation",
        )

    def delete_uploading_reservation(self, document_id: str | uuid.UUID) -> bool:
        """Conditionally delete an 'uploading' reservation row.

        Returns True if the row was deleted, False if it was already removed or transitioned.
        """
        doc_id = _validate_uuid(document_id)
        return self._execute_bool_tx(
            DELETE_UPLOADING_RESERVATION_SQL,
            (doc_id,),
            "delete uploading reservation",
            "Failed to delete uploading reservation",
        )

    def list_stale_uploading_documents(
        self,
        grace_period_seconds: float,
        limit: int,
    ) -> list[Document]:
        """Fetch a bounded batch of stale 'uploading' records without holding locks."""
        if grace_period_seconds <= 0:
            raise ValueError(f"grace_period_seconds must be positive, got {grace_period_seconds}")
        if limit <= 0:
            return []

        try:
            with self._db.connection() as conn:
                rows = conn.execute(
                    LIST_STALE_UPLOADING_DOCUMENTS_SQL,
                    (float(grace_period_seconds), limit),
                ).fetchall()
                return [_row_to_document(row) for row in rows]
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to list stale uploading documents: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to list stale uploading documents") from exc

    def recover_stale_uploading_to_queued(
        self,
        document_id: str | uuid.UUID,
        grace_period_seconds: float,
    ) -> Optional[Document]:
        """Conditionally promote a still-stale 'uploading' document to 'queued'."""
        doc_id = _validate_uuid(document_id)
        if grace_period_seconds <= 0:
            raise ValueError(f"grace_period_seconds must be positive, got {grace_period_seconds}")

        return self._execute_doc_tx(
            RECOVER_STALE_UPLOADING_TO_QUEUED_SQL,
            (doc_id, float(grace_period_seconds)),
            "recover stale uploading document",
            "Failed to recover stale uploading document",
        )

    def delete_stale_uploading_document(
        self,
        document_id: str | uuid.UUID,
        grace_period_seconds: float,
    ) -> bool:
        """Conditionally delete a still-stale 'uploading' document reservation."""
        doc_id = _validate_uuid(document_id)
        if grace_period_seconds <= 0:
            raise ValueError(f"grace_period_seconds must be positive, got {grace_period_seconds}")

        return self._execute_bool_tx(
            DELETE_STALE_UPLOADING_DOCUMENT_SQL,
            (doc_id, float(grace_period_seconds)),
            "delete stale uploading document",
            "Failed to delete stale uploading document",
        )

    def list_documents(self) -> list[Document]:
        """List all documents newest-first with deterministic secondary ordering."""
        try:
            with self._db.connection() as conn:
                rows = conn.execute(LIST_DOCUMENTS_SQL).fetchall()
                return [_row_to_document(row) for row in rows]
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to list documents: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to list documents") from exc

    def get_document(self, document_id: str | uuid.UUID) -> Document:
        """Retrieve a document by UUID."""
        doc_id = _validate_uuid(document_id)
        try:
            with self._db.connection() as conn:
                row = conn.execute(GET_DOCUMENT_SQL, (doc_id,)).fetchone()
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to fetch document: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to retrieve document") from exc

        if row is None:
            raise DocumentNotFoundError(f"Document with id '{doc_id}' not found")
        return _row_to_document(row)

    def get_document_by_content_sha256(self, content_sha256: str) -> Document | None:
        """Retrieve a document by its content SHA-256 hash if present, or None."""
        try:
            with self._db.connection() as conn:
                row = conn.execute(GET_DOCUMENT_BY_SHA256_SQL, (content_sha256,)).fetchone()
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to look up document by SHA-256: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to check duplicate document") from exc

        if row is None:
            return None
        return _row_to_document(row)

    def delete_document_returning_details(
        self, document_id: str | uuid.UUID
    ) -> tuple[str, int, Optional[str]]:
        """Delete a document and its cascaded chunks in one transaction, returning storage_path.

        Returns:
            Tuple of (canonical_document_id, chunks_removed, storage_path).

        Raises:
            ValueError: If document_id is not a valid UUID.
            DocumentNotFoundError: If document does not exist.
        """
        doc_id = _validate_uuid(document_id)
        try:
            with self._db.transaction() as conn:
                count_row = conn.execute(COUNT_CHUNKS_BY_DOCUMENT_SQL, (doc_id,)).fetchone()
                chunks_removed = int(count_row["chunk_total"]) if count_row is not None else 0
                deleted_row = conn.execute(DELETE_DOCUMENT_SQL, (doc_id,)).fetchone()
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to delete document: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to delete document") from exc

        if deleted_row is None:
            raise DocumentNotFoundError(f"Document with id '{doc_id}' not found")

        raw_storage_path = deleted_row.get("storage_path")
        storage_path = str(raw_storage_path) if raw_storage_path is not None else None
        return str(deleted_row["id"]), chunks_removed, storage_path

    def retry_document(self, document_id: str | uuid.UUID) -> Document:
        """Transition a failed document back to queued for manual retry."""
        doc_id = _validate_uuid(document_id)
        try:
            with self._db.transaction() as conn:
                existing = conn.execute(GET_DOCUMENT_FOR_UPDATE_SQL, (doc_id,)).fetchone()
                if existing is None:
                    raise DocumentNotFoundError(f"Document with id '{doc_id}' not found")

                current_status = str(existing["ingestion_status"])
                if current_status != "failed":
                    raise DocumentStateConflictError(
                        f"Document '{doc_id}' is in '{current_status}' state; only 'failed' documents can be retried"
                    )

                updated = conn.execute(RETRY_DOCUMENT_SQL, (doc_id,)).fetchone()
        except (DocumentNotFoundError, DocumentStateConflictError, DatabaseError):
            raise
        except psycopg.Error as exc:
            logger.error("Failed to retry document: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to schedule document retry") from exc

        if updated is None:
            raise DocumentStateConflictError(
                f"Document '{doc_id}' could not be transitioned to queued"
            )
        return _row_to_document(updated)

    def fail_expired_exhausted_jobs(self, max_attempts: int) -> int:
        """Mark expired processing jobs as failed when attempt_count has reached max_attempts."""
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
        try:
            with self._db.transaction() as conn:
                cur = conn.execute(FAIL_EXPIRED_EXHAUSTED_JOBS_SQL, (max_attempts,))
                return int(cur.rowcount or 0)
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to mark expired exhausted jobs: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to expire exhausted jobs") from exc

    def claim_ingestion_jobs(
        self,
        limit: int,
        lease_duration_seconds: int,
        max_attempts: int,
    ) -> list[Document]:
        """Atomically claim due queued jobs and expired processing leases up to limit."""
        if limit <= 0:
            return []
        if lease_duration_seconds <= 0:
            raise ValueError(f"lease_duration_seconds must be positive, got {lease_duration_seconds}")
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

        try:
            with self._db.transaction() as conn:
                rows = conn.execute(
                    CLAIM_INGESTION_JOBS_SQL,
                    (max_attempts, limit, lease_duration_seconds),
                ).fetchall()
                return [_row_to_document(row) for row in rows]
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to claim ingestion jobs: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to claim ingestion jobs") from exc

    def renew_document_lease(
        self,
        document_id: str | uuid.UUID,
        claim_token: str,
        lease_duration_seconds: int,
    ) -> bool:
        """Extend lease_until if the document is still processing under claim_token."""
        doc_id = _validate_uuid(document_id)
        if not claim_token or not isinstance(claim_token, str):
            raise ValueError("claim_token must be a non-empty string")
        if lease_duration_seconds <= 0:
            raise ValueError(f"lease_duration_seconds must be positive, got {lease_duration_seconds}")

        return self._execute_bool_tx(
            RENEW_DOCUMENT_LEASE_SQL,
            (lease_duration_seconds, doc_id, claim_token),
            "renew document lease",
            "Failed to renew document lease",
        )

    def release_claimed_job(
        self,
        document_id: str | uuid.UUID,
        claim_token: str,
    ) -> bool:
        """Release an unstarted claimed job back to queued during graceful worker shutdown."""
        doc_id = _validate_uuid(document_id)
        if not claim_token or not isinstance(claim_token, str):
            raise ValueError("claim_token must be a non-empty string")

        return self._execute_bool_tx(
            RELEASE_CLAIMED_JOB_SQL,
            (doc_id, claim_token),
            "release claimed job",
            "Failed to release claimed job",
        )

    def complete_document_ingestion(
        self,
        document_id: str | uuid.UUID,
        claim_token: str,
        chunks: Sequence[ChunkRecord],
    ) -> Document:
        """Atomically persist chunks and mark document ready if claim_token still matches."""
        doc_id = _validate_uuid(document_id)
        if not claim_token or not isinstance(claim_token, str):
            raise ValueError("claim_token must be a non-empty string")

        chunk_rows = _validate_chunk_records(chunks, expected_document_id=doc_id)
        chunk_count = len(chunk_rows)

        try:
            with self._db.transaction() as conn:
                current = conn.execute(GET_DOCUMENT_FOR_UPDATE_SQL, (doc_id,)).fetchone()
                if current is None:
                    raise StaleClaimError(f"Document '{doc_id}' no longer exists")
                if current.get("ingestion_status") != "processing":
                    raise StaleClaimError(
                        f"Document '{doc_id}' is in state '{current.get('ingestion_status')}', expected 'processing'"
                    )
                if current.get("claim_token") != claim_token:
                    raise StaleClaimError(f"Document '{doc_id}' claim_token no longer matches")

                conn.execute(DELETE_CHUNKS_BY_DOCUMENT_SQL, (doc_id,))
                if chunk_rows:
                    with conn.cursor() as cur:
                        cur.executemany(INSERT_CHUNK_SQL, chunk_rows)

                updated = conn.execute(
                    COMPLETE_DOCUMENT_INGESTION_SQL,
                    (chunk_count, doc_id, claim_token),
                ).fetchone()
                if updated is None:
                    raise StaleClaimError(
                        f"Document '{doc_id}' claim was lost before completion"
                    )
                return _row_to_document(updated)
        except (StaleClaimError, DatabaseError):
            raise
        except psycopg.Error as exc:
            logger.error("Failed to commit document ingestion: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to persist document chunks and status") from exc

    def record_document_failure(
        self,
        document_id: str | uuid.UUID,
        claim_token: str,
        failure_reason: str,
        retry_delay_seconds: Optional[float] = None,
    ) -> Optional[Document]:
        """Record a sanitized failure and either reschedule retry or mark permanently failed.

        Returns the updated Document, or None if the document was deleted or claim_token is stale.
        """
        doc_id = _validate_uuid(document_id)
        if not claim_token or not isinstance(claim_token, str):
            raise ValueError("claim_token must be a non-empty string")
        if retry_delay_seconds is not None and retry_delay_seconds < 0:
            raise ValueError(f"retry_delay_seconds must be non-negative, got {retry_delay_seconds}")

        if retry_delay_seconds is not None:
            sql = SCHEDULE_DOCUMENT_RETRY_SQL
            params: tuple[Any, ...] = (float(retry_delay_seconds), failure_reason, doc_id, claim_token)
        else:
            sql = MARK_DOCUMENT_FAILED_SQL
            params = (failure_reason, doc_id, claim_token)

        return self._execute_doc_tx(
            sql,
            params,
            "record document failure",
            "Failed to record document failure",
        )

    def search_similar_chunks(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        max_distance: Optional[float] = None,
    ) -> list[VectorSearchResult]:
        """Query PostgreSQL pgvector for the nearest chunks using cosine distance (<=>)."""
        float_query = _validate_vector(query_vector, label="query_vector")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ChunkValidationError(f"top_k must be a positive integer, got {top_k}")
        if max_distance is not None:
            if (
                isinstance(max_distance, bool)
                or not isinstance(max_distance, (int, float))
                or not math.isfinite(max_distance)
                or max_distance < 0.0
            ):
                raise ChunkValidationError(
                    f"max_distance must be a non-negative finite number, got {max_distance}"
                )

        pg_vector = Vector(float_query)
        try:
            with self._db.connection() as conn:
                if max_distance is not None:
                    rows = conn.execute(
                        SEARCH_SIMILAR_CHUNKS_FILTERED_SQL,
                        (pg_vector, pg_vector, top_k, float(max_distance)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        SEARCH_SIMILAR_CHUNKS_SQL,
                        (pg_vector, pg_vector, top_k),
                    ).fetchall()
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("PostgreSQL vector search failed: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to execute vector similarity search") from exc

        results: list[VectorSearchResult] = []
        for row in rows:
            raw_page = row.get("page_number")
            results.append(
                VectorSearchResult(
                    id=str(row["id"]),
                    document_id=str(row["document_id"]),
                    chunk_index=int(row["chunk_index"]),
                    text=row["chunk_text"],
                    filename=row["filename"],
                    file_type=row["file_type"],
                    page_number=int(raw_page) if raw_page is not None else None,
                    distance=float(row["distance"]),
                )
            )
        return results
