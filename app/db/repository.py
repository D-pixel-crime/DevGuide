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
    StoredChunkRecord,
    VectorSearchResult,
    format_chunk_id,
)
from app.models.document import Document

logger = get_logger("app.db.repository")


INSERT_DOCUMENT_SQL = """
INSERT INTO documents (id, filename, file_type, content_sha256, storage_path, chunk_count, created_at)
VALUES (%s, %s, %s, %s, %s, %s, %s);
""".strip()

INSERT_CHUNK_SQL = """
INSERT INTO document_chunks (id, document_id, chunk_index, chunk_text, page_number, embedding)
VALUES (%s, %s, %s, %s, %s, %s);
""".strip()

LIST_DOCUMENTS_SQL = """
SELECT id::text AS id, filename, file_type, content_sha256, storage_path, chunk_count, created_at
FROM documents
ORDER BY created_at DESC, id ASC;
""".strip()

GET_DOCUMENT_SQL = """
SELECT id::text AS id, filename, file_type, content_sha256, storage_path, chunk_count, created_at
FROM documents
WHERE id = %s;
""".strip()

GET_DOCUMENT_BY_SHA256_SQL = """
SELECT id::text AS id, filename, file_type, content_sha256, storage_path, chunk_count, created_at
FROM documents
WHERE content_sha256 = %s;
""".strip()

EXISTS_BY_SHA256_SQL = """
SELECT 1 FROM documents WHERE content_sha256 = %s LIMIT 1;
""".strip()

COUNT_CHUNKS_BY_DOCUMENT_SQL = """
SELECT COUNT(*) AS chunk_total FROM document_chunks WHERE document_id = %s;
""".strip()

DELETE_DOCUMENT_SQL = """
DELETE FROM documents WHERE id = %s RETURNING id::text AS id, storage_path;
""".strip()

GET_CHUNKS_BY_DOCUMENT_SQL = """
SELECT
    c.id,
    c.document_id::text AS document_id,
    c.chunk_index,
    c.chunk_text,
    d.filename,
    d.file_type,
    c.page_number
FROM document_chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.document_id = %s
ORDER BY c.chunk_index ASC;
""".strip()

GET_CHUNKS_WITH_EMBEDDINGS_BY_DOCUMENT_SQL = """
SELECT
    c.id,
    c.document_id::text AS document_id,
    c.chunk_index,
    c.chunk_text,
    d.filename,
    d.file_type,
    c.page_number,
    c.embedding
FROM document_chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.document_id = %s
ORDER BY c.chunk_index ASC;
""".strip()

SEARCH_SIMILAR_CHUNKS_SQL = """
SELECT
    c.id,
    c.document_id::text AS document_id,
    c.chunk_index,
    c.chunk_text,
    d.filename,
    d.file_type,
    c.page_number,
    c.distance
FROM (
    SELECT
        id,
        document_id,
        chunk_index,
        chunk_text,
        page_number,
        (embedding <=> %s) AS distance
    FROM document_chunks
    ORDER BY embedding <=> %s
    LIMIT %s
) c
JOIN documents d ON d.id = c.document_id
ORDER BY c.distance ASC;
""".strip()

SEARCH_SIMILAR_CHUNKS_FILTERED_SQL = """
SELECT
    c.id,
    c.document_id::text AS document_id,
    c.chunk_index,
    c.chunk_text,
    d.filename,
    d.file_type,
    c.page_number,
    c.distance
FROM (
    SELECT
        id,
        document_id,
        chunk_index,
        chunk_text,
        page_number,
        (embedding <=> %s) AS distance
    FROM document_chunks
    ORDER BY embedding <=> %s
    LIMIT %s
) c
JOIN documents d ON d.id = c.document_id
WHERE c.distance <= %s
ORDER BY c.distance ASC;
""".strip()


class DocumentRepositoryError(Exception):
    """Base exception for document repository domain errors."""


class DocumentNotFoundError(DocumentRepositoryError):
    """Raised when a requested document does not exist."""


class DuplicateDocumentError(DocumentRepositoryError):
    """Raised when a document with duplicate content_sha256 is inserted."""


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


def _row_to_document(row: dict[str, Any]) -> Document:
    """Map a PostgreSQL row dict to a Document domain model."""
    return Document(
        id=str(row["id"]),
        filename=row["filename"],
        file_type=row["file_type"],
        content_sha256=row["content_sha256"],
        chunk_count=int(row["chunk_count"]),
        created_at=_format_created_at(row["created_at"]),
        storage_path=row.get("storage_path"),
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

    def create_document(
        self,
        filename: str,
        file_type: str,
        content_sha256: str,
        chunk_count: int,
        document_id: str | uuid.UUID | None = None,
        storage_path: Optional[str] = None,
    ) -> Document:
        """Create and store a new document metadata record in PostgreSQL."""
        if chunk_count < 0:
            raise ValueError(f"chunk_count must be non-negative, got {chunk_count}")

        final_id = str(uuid.uuid4()) if document_id is None else _validate_uuid(document_id)
        created_at_dt = datetime.now(timezone.utc)
        created_at_str = created_at_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            with self._db.transaction() as conn:
                conn.execute(
                    INSERT_DOCUMENT_SQL,
                    (
                        final_id,
                        filename,
                        file_type,
                        content_sha256,
                        storage_path,
                        chunk_count,
                        created_at_dt,
                    ),
                )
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
            logger.error("Failed to create document: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to persist document metadata") from exc

        return Document(
            id=final_id,
            filename=filename,
            file_type=file_type,
            content_sha256=content_sha256,
            chunk_count=chunk_count,
            created_at=created_at_str,
            storage_path=storage_path,
        )

    def create_document_with_chunks(
        self,
        filename: str,
        file_type: str,
        content_sha256: str,
        chunks: Sequence[ChunkRecord],
        document_id: str | uuid.UUID | None = None,
        storage_path: Optional[str] = None,
    ) -> Document:
        """Insert a document and all of its embedded chunks atomically in one transaction."""
        final_id = str(uuid.uuid4()) if document_id is None else _validate_uuid(document_id)
        chunk_rows = _validate_chunk_records(chunks, expected_document_id=final_id)
        chunk_count = len(chunk_rows)
        created_at_dt = datetime.now(timezone.utc)
        created_at_str = created_at_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            with self._db.transaction() as conn:
                conn.execute(
                    INSERT_DOCUMENT_SQL,
                    (
                        final_id,
                        filename,
                        file_type,
                        content_sha256,
                        storage_path,
                        chunk_count,
                        created_at_dt,
                    ),
                )
                if chunk_rows:
                    with conn.cursor() as cur:
                        cur.executemany(INSERT_CHUNK_SQL, chunk_rows)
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
            logger.error("Failed to persist document and chunks: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to persist document and chunks") from exc

        return Document(
            id=final_id,
            filename=filename,
            file_type=file_type,
            content_sha256=content_sha256,
            chunk_count=chunk_count,
            created_at=created_at_str,
            storage_path=storage_path,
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

    def exists_by_content_sha256(self, content_sha256: str) -> bool:
        """Check if a document exists by its content SHA-256 without fetching columns."""
        try:
            with self._db.connection() as conn:
                row = conn.execute(EXISTS_BY_SHA256_SQL, (content_sha256,)).fetchone()
                return row is not None
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to check document existence by SHA-256: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to check duplicate document") from exc

    def delete_document(self, document_id: str | uuid.UUID) -> bool:
        """Delete a document by UUID (cascading to document_chunks). Returns True on success."""
        self.delete_document_returning_count(document_id)
        return True

    def delete_document_returning_count(self, document_id: str | uuid.UUID) -> tuple[str, int]:
        """Delete a document and its cascaded chunks in one transaction.

        Returns:
            Tuple of (canonical_document_id, chunks_removed).

        Raises:
            ValueError: If document_id is not a valid UUID.
            DocumentNotFoundError: If document does not exist.
        """
        canonical_id, chunks_removed, _ = self.delete_document_returning_details(document_id)
        return canonical_id, chunks_removed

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

    def get_chunks_by_document(
        self,
        document_id: str | uuid.UUID,
        include_embeddings: bool = False,
    ) -> list[StoredChunkRecord]:
        """Retrieve all stored chunk records for a given document UUID ordered by chunk_index."""
        doc_id = _validate_uuid(document_id)
        sql = (
            GET_CHUNKS_WITH_EMBEDDINGS_BY_DOCUMENT_SQL
            if include_embeddings
            else GET_CHUNKS_BY_DOCUMENT_SQL
        )
        try:
            with self._db.connection() as conn:
                rows = conn.execute(sql, (doc_id,)).fetchall()
        except DatabaseError:
            raise
        except psycopg.Error as exc:
            logger.error("Failed to retrieve document chunks: %s", type(exc).__name__)
            raise DatabaseStorageError("Failed to retrieve document chunks") from exc

        records: list[StoredChunkRecord] = []
        for row in rows:
            emb_val: Optional[list[float]] = None
            if include_embeddings and row.get("embedding") is not None:
                raw_emb = row["embedding"]
                emb_val = (
                    raw_emb.to_list()
                    if hasattr(raw_emb, "to_list")
                    else [float(x) for x in raw_emb]
                )
            records.append(
                StoredChunkRecord(
                    id=str(row["id"]),
                    document_id=str(row["document_id"]),
                    chunk_index=int(row["chunk_index"]),
                    text=row["chunk_text"],
                    filename=row["filename"],
                    file_type=row["file_type"],
                    page_number=row.get("page_number"),
                    embedding=emb_val,
                )
            )
        return records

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
