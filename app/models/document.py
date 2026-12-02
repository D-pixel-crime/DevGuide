"""Document metadata and durable ingestion job domain model."""

from dataclasses import dataclass
from typing import Literal, Optional

IngestionStatus = Literal["uploading", "queued", "processing", "ready", "failed"]

VALID_INGESTION_STATUSES: frozenset[str] = frozenset(
    {"uploading", "queued", "processing", "ready", "failed"}
)


@dataclass
class Document:
    """Document metadata and job state model aligned with PostgreSQL documents table."""

    id: str
    filename: str
    file_type: str
    content_sha256: str
    chunk_count: int
    created_at: str
    storage_path: Optional[str] = None
    ingestion_status: str = "ready"
    attempt_count: int = 0
    next_attempt_at: Optional[str] = None
    lease_until: Optional[str] = None
    claim_token: Optional[str] = None
    processing_started_at: Optional[str] = None
    failure_reason: Optional[str] = None
    updated_at: Optional[str] = None
