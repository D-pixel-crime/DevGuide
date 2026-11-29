"""Domain models for extracted pages, documents, deterministic chunks, and vector search records."""

from dataclasses import dataclass
from typing import Optional


class ChunkValidationError(ValueError):
    """Raised when chunk metadata, vector dimension, or ID validation fails."""


def format_chunk_id(document_id: str, chunk_index: int) -> str:
    """Format canonical deterministic chunk ID (<document_uuid>:<chunk_index>)."""
    return f"{document_id}:{chunk_index}"


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted text unit with optional 1-based physical page number.

    Attributes:
        text: Non-empty extracted text string.
        page_number: 1-indexed integer for PDF pages; None for Markdown/TXT.
    """

    text: str
    page_number: int | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    """Extracted document containing ordered extracted pages.

    Attributes:
        filename: Safe filename of the document.
        file_type: Normalized file type ('pdf', 'md', 'txt').
        content_sha256: Hexadecimal SHA-256 digest of original bytes.
        pages: Ordered list of extracted non-empty pages.
    """

    filename: str
    file_type: str
    content_sha256: str
    pages: list[ExtractedPage]

    @property
    def total_characters(self) -> int:
        """Total character count across all pages."""
        return sum(len(p.text) for p in self.pages)


@dataclass(frozen=True)
class DocumentChunk:
    """Deterministic character chunk representation.

    Attributes:
        chunk_index: Sequential 0-based integer across the entire document.
        text: Chunk text content.
        page_number: 1-indexed page number for PDF chunks; None for Markdown/TXT.
        document_id: Optional UUID string identifying the parent document.
    """

    chunk_index: int
    text: str
    page_number: int | None = None
    document_id: str | None = None

    @property
    def chunk_id(self) -> str | None:
        """Return formatted chunk ID (<document_uuid>:<chunk_index>) if document_id is set."""
        if self.document_id is not None:
            return format_chunk_id(self.document_id, self.chunk_index)
        return None


@dataclass(frozen=True)
class ChunkRecord:
    """Domain model for a document chunk and its embedding vector stored in PostgreSQL.

    Attributes:
        document_id: UUID string of the parent document.
        chunk_index: Sequential 0-based integer across the document.
        text: Non-empty chunk text content.
        embedding: Dense float embedding vector.
        filename: Safe filename of the parent document.
        file_type: File extension ('pdf', 'md', 'txt').
        page_number: 1-based page number for PDF chunks; None for Markdown/TXT.
        id: Optional explicit chunk ID (defaults to format_chunk_id).
    """

    document_id: str
    chunk_index: int
    text: str
    embedding: list[float]
    filename: str = ""
    file_type: str = ""
    page_number: Optional[int] = None
    id: Optional[str] = None

    @property
    def chunk_id(self) -> str:
        """Deterministic chunk ID."""
        if self.id is not None:
            return self.id
        return format_chunk_id(self.document_id, self.chunk_index)

    @classmethod
    def from_document_chunk(
        cls,
        chunk: DocumentChunk,
        embedding: list[float],
        filename: str = "",
        file_type: str = "",
    ) -> "ChunkRecord":
        """Construct a ChunkRecord from a DocumentChunk and an embedding vector."""
        if chunk.document_id is None:
            raise ChunkValidationError(
                "Cannot construct ChunkRecord from DocumentChunk without document_id"
            )
        return cls(
            document_id=chunk.document_id,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            embedding=embedding,
            filename=filename,
            file_type=file_type,
            page_number=chunk.page_number,
        )


@dataclass(frozen=True)
class VectorSearchResult:
    """Result item from a PostgreSQL pgvector cosine similarity search.

    Attributes:
        id: Chunk ID (<document_uuid>:<chunk_index>).
        document_id: UUID string of the parent document.
        chunk_index: Sequential 0-based integer across the document.
        text: Raw chunk text.
        filename: Safe filename.
        file_type: Normalized file type.
        page_number: 1-based page number for PDF chunks; None for Markdown/TXT.
        distance: Raw geometric cosine distance returned by pgvector <=> (0.0 to 2.0).
    """

    id: str
    document_id: str
    chunk_index: int
    text: str
    filename: str
    file_type: str
    page_number: Optional[int]
    distance: float


@dataclass(frozen=True)
class StoredChunkRecord:
    """Stored chunk record retrieved from PostgreSQL.

    Attributes:
        id: Chunk ID.
        document_id: UUID string of the parent document.
        chunk_index: Sequential 0-based integer across the document.
        text: Raw chunk text.
        filename: Safe filename.
        file_type: Normalized file type.
        page_number: 1-based page number for PDF chunks; None for Markdown/TXT.
        embedding: Optional embedding vector if requested.
    """

    id: str
    document_id: str
    chunk_index: int
    text: str
    filename: str
    file_type: str
    page_number: Optional[int]
    embedding: Optional[list[float]] = None
