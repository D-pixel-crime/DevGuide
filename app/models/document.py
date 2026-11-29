"""Document metadata domain model."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Document:
    """Document metadata model aligned with PostgreSQL documents table."""

    id: str
    filename: str
    file_type: str
    content_sha256: str
    chunk_count: int
    created_at: str
    storage_path: Optional[str] = None
