"""Database and PostgreSQL/pgvector repository layer for DevGuide."""

from app.db.postgres import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseError,
    DatabaseStorageError,
    PostgresDatabase,
    check_postgres_readiness,
    configure_pgvector_connection,
)
from app.db.repository import (
    DocumentNotFoundError,
    DocumentRepository,
    DocumentRepositoryError,
    DocumentStateConflictError,
    DuplicateDocumentError,
    StaleClaimError,
)
from app.models.chunk import (
    ChunkRecord,
    ChunkValidationError,
    VectorSearchResult,
    format_chunk_id,
)

__all__ = [
    "DatabaseError",
    "DatabaseConfigurationError",
    "DatabaseConnectionError",
    "DatabaseStorageError",
    "PostgresDatabase",
    "check_postgres_readiness",
    "configure_pgvector_connection",
    "DocumentNotFoundError",
    "DocumentRepository",
    "DocumentRepositoryError",
    "DocumentStateConflictError",
    "DuplicateDocumentError",
    "StaleClaimError",
    "ChunkRecord",
    "ChunkValidationError",
    "VectorSearchResult",
    "format_chunk_id",
]
