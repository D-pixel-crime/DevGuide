"""Document upload validation, text extraction, character chunking, and ingestion orchestration."""

import hashlib
import pathlib
import threading
import unicodedata
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NoReturn, Optional

import pymupdf

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.postgres import DatabaseError
from app.db.repository import (
    DocumentNotFoundError,
    DocumentRepository,
    DocumentStateConflictError,
    DuplicateDocumentError,
)
from app.models.chunk import ChunkRecord, DocumentChunk, ExtractedDocument, ExtractedPage
from app.models.document import Document
from app.models.upload import ValidatedUpload
from app.services.embedding import GeminiEmbeddingAdapter
from app.services.storage import (
    StorageConfigurationError,
    StorageDeletionError,
    StorageObjectNotFoundError,
    StorageUploadError,
    SupabaseStorageAdapter,
    build_storage_path,
    content_type_for_file_type,
)

logger = get_logger("app.services.ingestion")

# Supported file extensions
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".md", ".txt"})

# Windows reserved device names
WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "COM1",
        "COM2",
        "COM3",
        "COM4",
        "COM5",
        "COM6",
        "COM7",
        "COM8",
        "COM9",
        "LPT1",
        "LPT2",
        "LPT3",
        "LPT4",
        "LPT5",
        "LPT6",
        "LPT7",
        "LPT8",
        "LPT9",
    }
)


class IngestionError(Exception):
    """Base exception for document ingestion, extraction, and chunking errors."""


class FileValidationError(IngestionError, ValueError):
    """Raised when an uploaded file fails validation checks."""


class UnsupportedFileTypeError(FileValidationError):
    """Raised when an uploaded file extension is not supported."""


class FileSizeLimitExceededError(FileValidationError):
    """Raised when an uploaded file exceeds the MAX_UPLOAD_MB size limit."""


class EmptyFileError(FileValidationError):
    """Raised when an uploaded file is empty (0 bytes)."""


class InvalidFilenameError(FileValidationError):
    """Raised when an uploaded file has an invalid or unsafe filename."""


class FileContentMismatchError(FileValidationError):
    """Raised when file content does not match its declared extension."""


class InvalidEncodingError(FileValidationError):
    """Raised when a text file is not strictly valid UTF-8."""


class TextExtractionError(IngestionError):
    """Raised when text extraction from a file fails."""


class CorruptPDFError(TextExtractionError):
    """Raised when a PDF file is corrupt or unreadable."""


class ImageOnlyPDFError(TextExtractionError):
    """Raised when a PDF contains only images and no extractable text."""


class EmptyExtractionError(TextExtractionError):
    """Raised when a file contains no extractable non-whitespace text."""


class ChunkingError(IngestionError, ValueError):
    """Raised when chunking parameters are invalid or chunking fails."""


@dataclass(frozen=True)
class DocumentDeletionResult:
    """Result of a document deletion operation in PostgreSQL."""

    id: str
    deleted: bool
    chunks_removed: int


def validate_filename(filename: str) -> str:
    """Validate and sanitize an uploaded document filename.

    Enforces filename safety: rejects empty/whitespace names, Unicode control characters
    (category Cc), colons (blocking drive-relative paths and NTFS alternate data streams),
    path traversal, path separators, hidden/dot files, Windows reserved device names,
    trailing dots/spaces, excessive length, and unsupported file extensions.

    Args:
        filename: Raw input filename.

    Returns:
        Safe, normalized filename string.

    Raises:
        InvalidFilenameError: If the filename is unsafe or malformed.
        UnsupportedFileTypeError: If the file extension is not supported.
    """
    if not isinstance(filename, str) or not filename.strip():
        raise InvalidFilenameError("Filename must be a non-empty string")

    # Reject Unicode control characters (Unicode General Category 'Cc')
    if any(unicodedata.category(c) == "Cc" for c in filename):
        raise InvalidFilenameError("Filename contains invalid Unicode control characters")

    # Reject colon characters (blocks Windows drive-relative paths and NTFS alternate data streams)
    if ":" in filename:
        raise InvalidFilenameError(
            f"Filename must not contain colon characters: {filename!r}"
        )

    # Reject leading/trailing whitespace or trailing dots
    if filename.startswith(" ") or filename.endswith((" ", ".")):
        raise InvalidFilenameError(
            f"Filename must not have leading/trailing whitespace or trailing dots: {filename!r}"
        )

    # Reject path separators and path traversal
    if "/" in filename or "\\" in filename:
        raise InvalidFilenameError(
            f"Filename must not contain path separators or directory components: {filename!r}"
        )
    if ".." in filename:
        raise InvalidFilenameError(
            f"Filename must not contain path traversal sequences ('..'): {filename!r}"
        )

    clean_name = filename.strip()

    # Reject hidden files or files without stem (e.g. '.pdf', '.txt')
    if clean_name.startswith("."):
        raise InvalidFilenameError(
            f"Hidden files or extension-only filenames are not allowed: {filename!r}"
        )

    # Reject filenames exceeding standard filesystem length (255 chars)
    if len(clean_name) > 255:
        raise InvalidFilenameError(
            f"Filename exceeds maximum length of 255 characters (got {len(clean_name)})"
        )

    path = pathlib.PurePath(clean_name)
    stem_upper = path.stem.upper()
    if stem_upper in WINDOWS_RESERVED_NAMES:
        raise InvalidFilenameError(
            f"Filename stem {stem_upper!r} is a reserved system device name"
        )

    ext = path.suffix.lower()
    if not ext:
        raise UnsupportedFileTypeError(
            "Filename is missing a file extension. Allowed types: .pdf, .md, .txt"
        )

    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext}'. Allowed types: .pdf, .md, .txt"
        )

    return clean_name


def validate_upload(
    filename: str,
    content: bytes | bytearray,
    max_upload_mb: Optional[int] = None,
) -> ValidatedUpload:
    """Validate raw file upload and construct an in-memory ValidatedUpload representation.

    Validates filename safety, extension, file size, content consistency, and encoding.
    Does not persist the file to disk. Computes SHA-256 digest from exact original bytes.

    Args:
        filename: Raw uploaded filename.
        content: Raw uploaded file bytes.
        max_upload_mb: Optional max upload size limit in MB (defaults to Settings.MAX_UPLOAD_MB).

    Returns:
        ValidatedUpload domain object.

    Raises:
        FileValidationError: For invalid filenames, sizes, content mismatches, or encodings.
    """
    if not isinstance(content, (bytes, bytearray)):
        raise FileValidationError(
            f"File content must be bytes or bytearray, got {type(content).__name__}"
        )

    raw_bytes = bytes(content)
    safe_filename = validate_filename(filename)
    ext = pathlib.PurePath(safe_filename).suffix.lower()
    file_type = ext.lstrip(".")

    # Size validation
    settings = get_settings()
    limit_mb = max_upload_mb if max_upload_mb is not None else settings.MAX_UPLOAD_MB
    max_bytes = limit_mb * 1024 * 1024
    byte_len = len(raw_bytes)

    if byte_len == 0:
        raise EmptyFileError("File is empty (0 bytes)")

    if byte_len > max_bytes:
        raise FileSizeLimitExceededError(
            f"File size exceeds maximum allowed upload limit of {limit_mb} MB ({max_bytes} bytes)"
        )

    # Content consistency validation
    if file_type == "pdf":
        if b"%PDF-" not in raw_bytes[:1024]:
            raise FileContentMismatchError(
                "File extension is .pdf but content is missing valid %PDF- header"
            )
        try:
            with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
                if not doc.is_pdf:
                    raise FileContentMismatchError(
                        "PyMuPDF failed to recognize stream as valid PDF"
                    )
        except FileValidationError:
            raise
        except Exception as exc:
            raise CorruptPDFError(f"Malformed or corrupt PDF file: {exc}") from exc

    elif file_type in ("md", "txt"):
        if b"%PDF-" in raw_bytes[:1024]:
            raise FileContentMismatchError(
                f"File extension is .{file_type} but content contains PDF binary header"
            )
        if b"\x00" in raw_bytes:
            raise FileContentMismatchError(
                f"File extension is .{file_type} but content contains binary/null byte data"
            )
        try:
            raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise InvalidEncodingError(
                f"File content is not valid UTF-8: {exc}"
            ) from exc

    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    return ValidatedUpload(
        filename=safe_filename,
        file_type=file_type,
        content=raw_bytes,
        content_sha256=content_sha256,
    )


def extract_text(upload: ValidatedUpload) -> ExtractedDocument:
    """Extract text from a validated document upload.

    For PDF: Extracts text per page using PyMuPDF, preserving 1-based page numbers.
             Empty/unextractable or image-only PDFs raise explicit errors. No OCR.
    For MD/TXT: Decodes as UTF-8 string with page_number=None. Empty or whitespace-only
                content raises explicit error.

    Args:
        upload: ValidatedUpload domain object.

    Returns:
        ExtractedDocument containing ordered non-empty ExtractedPage objects.

    Raises:
        CorruptPDFError: If PDF structure is invalid, corrupt, or encrypted.
        ImageOnlyPDFError: If PDF contains images but zero extractable text.
        EmptyExtractionError: If extracted text is completely empty or whitespace-only.
        InvalidEncodingError: If text decoding fails.
        UnsupportedFileTypeError: If file_type is unknown.
    """
    if upload.file_type == "pdf":
        try:
            with pymupdf.open(stream=upload.content, filetype="pdf") as doc:
                if doc.is_encrypted:
                    raise CorruptPDFError("PDF document is encrypted or password-protected")

                if doc.page_count == 0:
                    raise EmptyExtractionError("PDF document has 0 pages")

                pages: list[ExtractedPage] = []
                has_images = False
                total_extracted_chars = 0

                for page_idx in range(doc.page_count):
                    page = doc[page_idx]
                    page_num = page_idx + 1  # 1-based physical page number

                    if not has_images and len(page.get_images()) > 0:
                        has_images = True

                    page_text = page.get_text()
                    if page_text and page_text.strip():
                        total_extracted_chars += len(page_text.strip())
                        pages.append(ExtractedPage(text=page_text, page_number=page_num))

                if total_extracted_chars == 0:
                    if has_images:
                        raise ImageOnlyPDFError(
                            "PDF contains only images and no extractable text; OCR is not supported"
                        )
                    raise EmptyExtractionError("PDF contains no extractable text")

                return ExtractedDocument(
                    filename=upload.filename,
                    file_type=upload.file_type,
                    content_sha256=upload.content_sha256,
                    pages=pages,
                )
        except (CorruptPDFError, ImageOnlyPDFError, EmptyExtractionError):
            raise
        except Exception as exc:
            raise CorruptPDFError(f"Failed to extract text from PDF: {exc}") from exc

    elif upload.file_type in ("md", "txt"):
        try:
            text = upload.content.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise InvalidEncodingError(f"File content is not valid UTF-8: {exc}") from exc

        if not text.strip():
            raise EmptyExtractionError(
                "File contains no extractable text (empty or whitespace only)"
            )

        return ExtractedDocument(
            filename=upload.filename,
            file_type=upload.file_type,
            content_sha256=upload.content_sha256,
            pages=[ExtractedPage(text=text, page_number=None)],
        )

    raise UnsupportedFileTypeError(f"Unsupported file type: {upload.file_type!r}")


def _resolve_chunk_params(
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> tuple[int, int]:
    """Resolve and validate chunk_size and chunk_overlap parameters."""
    settings = get_settings()
    size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

    if size <= 0:
        raise ChunkingError(f"chunk_size must be positive, got {size}")
    if overlap < 0:
        raise ChunkingError(f"chunk_overlap must be non-negative, got {overlap}")
    if overlap >= size:
        raise ChunkingError(
            f"chunk_overlap ({overlap}) must be strictly smaller than chunk_size ({size})"
        )
    return size, overlap


def chunk_text(
    text: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> list[str]:
    """Deterministically partition a text string into overlapping character chunks.

    Args:
        text: Text string to chunk.
        chunk_size: Character length of each chunk (defaults to Settings.CHUNK_SIZE).
        chunk_overlap: Overlap character count between consecutive chunks (defaults to Settings.CHUNK_OVERLAP).

    Returns:
        List of chunk strings. Returns empty list if text is empty.

    Raises:
        ChunkingError: If chunk_size <= 0, chunk_overlap < 0, or chunk_overlap >= chunk_size.
    """
    size, overlap = _resolve_chunk_params(chunk_size, chunk_overlap)

    if not text:
        return []

    text_len = len(text)
    if text_len <= size:
        return [text]

    chunks: list[str] = []
    step = size - overlap
    start = 0

    while start < text_len:
        end = min(start + size, text_len)
        chunks.append(text[start:end])
        if end == text_len:
            break
        start += step

    return chunks


def chunk_document(
    document: ExtractedDocument | Sequence[ExtractedPage],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    document_id: Optional[str] = None,
) -> list[DocumentChunk]:
    """Chunk extracted document pages while preserving page boundaries and global chunk indexes.

    For PDF: Chunks each page independently without crossing page boundaries.
    For MD/TXT: Chunks document text with page_number=None.
    Maintains a sequential 0-based chunk_index across the entire document.

    Args:
        document: ExtractedDocument or sequence of ExtractedPage objects.
        chunk_size: Character length of each chunk (defaults to Settings.CHUNK_SIZE).
        chunk_overlap: Overlap character count between consecutive chunks (defaults to Settings.CHUNK_OVERLAP).
        document_id: Optional UUID of the document for formatting chunk IDs.

    Returns:
        List of DocumentChunk domain objects.

    Raises:
        ChunkingError: If chunking parameters are invalid.
    """
    size, overlap = _resolve_chunk_params(chunk_size, chunk_overlap)

    pages = document.pages if isinstance(document, ExtractedDocument) else list(document)
    all_chunks: list[DocumentChunk] = []
    global_chunk_index = 0

    for page in pages:
        text_slices = chunk_text(page.text, chunk_size=size, chunk_overlap=overlap)
        for text_slice in text_slices:
            all_chunks.append(
                DocumentChunk(
                    chunk_index=global_chunk_index,
                    text=text_slice,
                    page_number=page.page_number,
                    document_id=document_id,
                )
            )
            global_chunk_index += 1

    return all_chunks


def build_chunk_records_for_upload(
    upload: ValidatedUpload,
    document_id: str,
    embedding_adapter: GeminiEmbeddingAdapter,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> list[ChunkRecord]:
    """Extract text, chunk deterministically, embed chunks, and construct ChunkRecord items."""
    extracted_doc = extract_text(upload)

    chunks = chunk_document(
        extracted_doc,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        document_id=document_id,
    )
    if not chunks:
        raise EmptyExtractionError("Document produced 0 text chunks")

    texts = [chunk.text for chunk in chunks]
    embeddings = embedding_adapter.embed_texts(texts)

    return [
        ChunkRecord.from_document_chunk(
            chunk=chunk,
            embedding=emb,
            filename=upload.filename,
            file_type=upload.file_type,
        )
        for chunk, emb in zip(chunks, embeddings)
    ]


class _UploadHeartbeat:
    """Lightweight per-upload heartbeat thread refreshing updated_at during Storage upload."""

    def __init__(
        self,
        repository: DocumentRepository,
        document_id: str,
        interval_seconds: float,
    ) -> None:
        self._repository = repository
        self._document_id = document_id
        self._interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self.ownership_lost = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"upload-heartbeat-{document_id[:8]}",
            daemon=False,
        )

    def start(self) -> None:
        """Start periodic reservation heartbeat."""
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal heartbeat thread to stop and wait until it exits completely."""
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(
                    "Upload heartbeat thread for document %s still running after %.1fs; waiting for exit",
                    self._document_id,
                    timeout,
                )
                self._thread.join()

    def _run(self) -> None:
        while not self._stop_event.wait(timeout=self._interval_seconds):
            try:
                renewed = self._repository.renew_upload_reservation(self._document_id)
            except Exception as exc:
                logger.warning(
                    "Upload reservation heartbeat failed for document %s: %s",
                    self._document_id,
                    type(exc).__name__,
                )
                continue

            if not renewed:
                logger.warning(
                    "Lost upload reservation ownership for document %s (no longer uploading)",
                    self._document_id,
                )
                self.ownership_lost.set()
                self._stop_event.set()
                break


class IngestionService:
    """Orchestration service for asynchronous document enqueueing, metadata lookup, retry, and deletion.

    Coordinates document upload validation, duplicate short-circuiting, Supabase Storage
    retention of original bytes, queued job creation in PostgreSQL, manual retries, and deletion.
    Text extraction, chunking, embedding generation, and chunk persistence run exclusively in
    the in-process background worker pool.
    """

    def __init__(
        self,
        repository: Optional[DocumentRepository] = None,
        storage_adapter: Optional[SupabaseStorageAdapter] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        """Initialize IngestionService with optional injectable dependencies."""
        self._settings = settings if settings is not None else get_settings()
        self._repository = (
            repository
            if repository is not None
            else DocumentRepository(settings=self._settings)
        )
        self._storage_adapter = (
            storage_adapter
            if storage_adapter is not None
            else SupabaseStorageAdapter(settings=self._settings)
        )

    @property
    def repository(self) -> DocumentRepository:
        """Configured PostgreSQL document repository."""
        return self._repository

    @property
    def storage_adapter(self) -> SupabaseStorageAdapter:
        """Configured Supabase Storage adapter."""
        return self._storage_adapter

    def _best_effort_delete_storage_object(
        self,
        document_id: str,
        storage_path: str,
    ) -> None:
        """Attempt to delete an uploaded Storage object after a post-upload conflict."""
        try:
            self._storage_adapter.delete_object(storage_path)
        except StorageObjectNotFoundError:
            return
        except Exception as cleanup_exc:
            logger.error(
                "Failed to clean up Supabase Storage object after upload completion conflict "
                "(document_id=%s, storage_path=%s, operation=cleanup_delete): %s",
                document_id,
                storage_path,
                type(cleanup_exc).__name__,
            )

    def _best_effort_delete_uploading_reservation(self, document_id: str) -> None:
        """Attempt to conditionally remove an 'uploading' reservation row."""
        try:
            self._repository.delete_uploading_reservation(document_id)
        except Exception as cleanup_exc:
            logger.error(
                "Failed to remove uploading document reservation after Storage failure "
                "(document_id=%s, operation=cleanup_reservation): %s",
                document_id,
                type(cleanup_exc).__name__,
            )

    def _cleanup_after_storage_upload_failure(
        self,
        document_id: str,
        storage_path: str,
        exc: Exception,
    ) -> None:
        """Clean up safely after a Storage upload error without deleting reservations on uncertain outcomes."""
        is_definitive_no_op = isinstance(exc, (StorageConfigurationError, ValueError)) or (
            isinstance(exc, StorageUploadError) and exc.is_definitive
        )
        if is_definitive_no_op:
            self._best_effort_delete_uploading_reservation(document_id)
            return

        logger.warning(
            "Storage upload failed with uncertain outcome; retaining uploading reservation for stale recovery "
            "(document_id=%s, storage_path=%s, error_type=%s)",
            document_id,
            storage_path,
            type(exc).__name__,
        )

    def _handle_zero_row_upload_completion(
        self,
        document_id: str,
        storage_path: str,
    ) -> NoReturn:
        """Handle zero-row mark_upload_queued() without deleting objects referenced by recovered rows."""
        try:
            current = self._repository.get_document(document_id)
        except DocumentNotFoundError as exc:
            self._best_effort_delete_storage_object(
                document_id=document_id,
                storage_path=storage_path,
            )
            raise DocumentStateConflictError(
                f"Upload reservation for document '{document_id}' no longer exists"
            ) from exc
        except DatabaseError as exc:
            logger.error(
                "Failed to inspect document state after zero-row upload completion; "
                "preserving Storage object (document_id=%s, storage_path=%s): %s",
                document_id,
                storage_path,
                type(exc).__name__,
            )
            raise
        except Exception as exc:
            logger.error(
                "Unexpected error inspecting document state after zero-row upload completion; "
                "preserving Storage object (document_id=%s, storage_path=%s): %s",
                document_id,
                storage_path,
                type(exc).__name__,
            )
            raise DocumentStateConflictError(
                f"Upload reservation for document '{document_id}' is no longer in 'uploading' state"
            ) from exc

        logger.warning(
            "Upload completion lost race against existing document state '%s'; "
            "preserving Storage object (document_id=%s, storage_path=%s)",
            current.ingestion_status,
            document_id,
            storage_path,
        )
        raise DocumentStateConflictError(
            f"Upload reservation for document '{document_id}' is already in '{current.ingestion_status}' state"
        )

    def enqueue_document(
        self,
        filename: str,
        content: bytes | bytearray,
    ) -> Document:
        """Validate, reserve an 'uploading' row, upload bytes to Storage with heartbeat, and queue the job.

        Pipeline:
        1. validate_upload: validates filename, size, file_type, content consistency, sha256.
        2. Duplicate check by SHA-256 against PostgreSQL; reject before reserving or uploading.
        3. Generate document UUID and server-generated storage path '<document_uuid>/<safe_filename>'.
        4. Insert an 'uploading' reservation row in a short PostgreSQL transaction (committed
           and closed before contacting Supabase Storage).
        5. Upload original bytes to private Supabase Storage bucket outside any DB transaction
           while a per-upload heartbeat thread refreshes updated_at = NOW() conditionally.
           On Storage error, retain the 'uploading' reservation for ambiguous failures and
           only remove it directly when it is certain no Storage object was created.
        6. Conditionally transition 'uploading' -> 'queued' (WHERE id = doc_id AND ingestion_status = 'uploading').
           If 0 rows are affected, inspect current DB state: only delete Storage if confirmed absent,
           preserve Storage if the document exists or lookup fails, and never return 202.
        """
        upload = validate_upload(
            filename=filename,
            content=content,
            max_upload_mb=self._settings.MAX_UPLOAD_MB,
        )

        existing_doc = self._repository.get_document_by_content_sha256(upload.content_sha256)
        if existing_doc is not None:
            raise DuplicateDocumentError(
                f"Document with identical content SHA-256 hash already exists (ID: {existing_doc.id})"
            )

        doc_id = str(uuid.uuid4())
        storage_path = build_storage_path(doc_id, upload.filename)

        self._repository.create_uploading_document(
            filename=upload.filename,
            file_type=upload.file_type,
            content_sha256=upload.content_sha256,
            document_id=doc_id,
            storage_path=storage_path,
        )

        heartbeat = _UploadHeartbeat(
            repository=self._repository,
            document_id=doc_id,
            interval_seconds=self._settings.effective_upload_heartbeat_interval_seconds,
        )
        heartbeat.start()
        try:
            try:
                self._storage_adapter.upload_bytes(
                    storage_path=storage_path,
                    content=upload.content,
                    content_type=content_type_for_file_type(upload.file_type),
                )
            finally:
                heartbeat.stop()
        except Exception as upload_exc:
            self._cleanup_after_storage_upload_failure(
                document_id=doc_id,
                storage_path=storage_path,
                exc=upload_exc,
            )
            raise

        try:
            queued_doc = self._repository.mark_upload_queued(doc_id)
        except Exception as exc:
            logger.error(
                "Failed to transition uploading document to queued; "
                "retaining Storage object for recovery (document_id=%s): %s",
                doc_id,
                type(exc).__name__,
            )
            raise

        if queued_doc is None:
            self._handle_zero_row_upload_completion(
                document_id=doc_id,
                storage_path=storage_path,
            )

        return queued_doc

    def retry_document(self, document_id: str) -> Document:
        """Manually re-queue a failed document for ingestion processing."""
        return self._repository.retry_document(document_id)

    def delete_document(self, document_id: str) -> DocumentDeletionResult:
        """Delete a document and its cascaded vector chunks, then remove its Storage object."""
        canonical_id, chunks_removed, storage_path = (
            self._repository.delete_document_returning_details(document_id)
        )

        if storage_path:
            try:
                self._storage_adapter.delete_object(storage_path)
            except StorageObjectNotFoundError:
                logger.info(
                    "Storage object already absent during document deletion "
                    "(document_id=%s, storage_path=%s)",
                    canonical_id,
                    storage_path,
                )
            except Exception as exc:
                logger.error(
                    "Failed to delete document object from Supabase Storage after PostgreSQL deletion "
                    "(document_id=%s, storage_path=%s, operation=delete): %s",
                    canonical_id,
                    storage_path,
                    type(exc).__name__,
                )
                raise StorageDeletionError(
                    f"Document '{canonical_id}' was deleted from PostgreSQL, "
                    "but removing its file from Supabase Storage failed"
                ) from exc

        return DocumentDeletionResult(
            id=canonical_id,
            deleted=True,
            chunks_removed=chunks_removed,
        )

    def get_document(self, document_id: str) -> Document:
        """Retrieve document metadata by document ID.

        Args:
            document_id: UUID string of the document.

        Returns:
            Document metadata model.

        Raises:
            DocumentNotFoundError: If document does not exist.
            ValueError: If document_id is not a valid UUID string.
        """
        return self._repository.get_document(document_id)

    def list_documents(self) -> list[Document]:
        """List all indexed documents ordered newest first.

        Returns:
            List of Document metadata models.
        """
        return self._repository.list_documents()
