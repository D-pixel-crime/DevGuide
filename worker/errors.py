"""Failure classification, bounded backoff calculation, and error sanitization."""

import re
from dataclasses import dataclass

from app.db.postgres import DatabaseConnectionError, DatabaseStorageError
from app.models.chunk import ChunkValidationError
from app.services.embedding import (
    EmbeddingAuthenticationError,
    EmbeddingProviderError,
    InvalidEmbeddingResponseError,
    MissingApiKeyError,
)
from app.services.ingestion import (
    ChunkingError,
    CorruptPDFError,
    EmptyExtractionError,
    FileValidationError,
    ImageOnlyPDFError,
    InvalidEncodingError,
    UnsupportedFileTypeError,
)
from app.services.storage import (
    StorageConfigurationError,
    StorageConnectionError,
    StorageDownloadError,
    StorageObjectNotFoundError,
)

_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z_-]{10,}"), "[REDACTED_KEY]"),
    (re.compile(r"eyJ[0-9A-Za-z._-]{10,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]+"), "Bearer [REDACTED]"),
    (re.compile(r"(?i)(?:api[_-]?key|token|secret|password)\s*[:=]\s*\S+"), "[REDACTED_CREDENTIAL]"),
    (re.compile(r"postgres(?:ql)?://\S+"), "[REDACTED_DB_URL]"),
    (re.compile(r"https?://\S+"), "[REDACTED_URL]"),
)

_FIXED_SAFE_MESSAGES: tuple[tuple[type[BaseException], str], ...] = (
    (DatabaseConnectionError, "Temporary PostgreSQL connection failure"),
    (DatabaseStorageError, "Temporary PostgreSQL storage failure"),
    (StorageObjectNotFoundError, "Stored original file was not found in Supabase Storage"),
    (StorageConfigurationError, "Supabase Storage configuration is missing or invalid"),
    (StorageConnectionError, "Temporary Supabase Storage connection failure"),
    (StorageDownloadError, "Temporary Supabase Storage download failure"),
    (MissingApiKeyError, "Gemini API key is missing or empty"),
    (EmbeddingAuthenticationError, "Gemini authentication failed"),
)


class DocumentIntegrityError(Exception):
    """Raised when a queued document lacks storage metadata or fails SHA-256 verification."""


@dataclass(frozen=True)
class FailureClassification:
    """Classification of a worker processing exception."""

    is_transient: bool
    reason: str


def sanitize_failure_reason(exc: Exception, max_length: int = 300) -> str:
    """Return a safe, single-line failure reason without secrets or stack traces."""
    for exc_type, safe_msg in _FIXED_SAFE_MESSAGES:
        if isinstance(exc, exc_type):
            return safe_msg[:max_length]

    if isinstance(
        exc,
        (
            CorruptPDFError,
            ImageOnlyPDFError,
            EmptyExtractionError,
            InvalidEncodingError,
            UnsupportedFileTypeError,
            FileValidationError,
            ChunkingError,
            ChunkValidationError,
            DocumentIntegrityError,
            EmbeddingProviderError,
            InvalidEmbeddingResponseError,
        ),
    ):
        raw = str(exc).splitlines()[0].strip() if str(exc) else type(exc).__name__
        cleaned = raw
        for pattern, replacement in _SENSITIVE_PATTERNS:
            cleaned = pattern.sub(replacement, cleaned)
        cleaned = " ".join(cleaned.split())
        if not cleaned:
            cleaned = type(exc).__name__
        if len(cleaned) > max_length:
            cleaned = cleaned[: max_length - 3].rstrip() + "..."
        return cleaned

    if isinstance(exc, TimeoutError):
        return "Network or upstream request timed out"
    if isinstance(exc, ConnectionError):
        return "Network connection error during document processing"

    return f"Unexpected processing error ({type(exc).__name__})"[:max_length]


def classify_failure(exc: Exception) -> FailureClassification:
    """Classify an exception as transient (retryable) or permanent (non-retryable)."""
    reason = sanitize_failure_reason(exc)

    if isinstance(
        exc,
        (
            CorruptPDFError,
            ImageOnlyPDFError,
            EmptyExtractionError,
            InvalidEncodingError,
            UnsupportedFileTypeError,
            FileValidationError,
            ChunkingError,
            ChunkValidationError,
            DocumentIntegrityError,
            StorageObjectNotFoundError,
            StorageConfigurationError,
            MissingApiKeyError,
            EmbeddingAuthenticationError,
            ValueError,
        ),
    ):
        return FailureClassification(is_transient=False, reason=reason)

    if isinstance(
        exc,
        (
            DatabaseConnectionError,
            DatabaseStorageError,
            StorageConnectionError,
            StorageDownloadError,
            EmbeddingProviderError,
            InvalidEmbeddingResponseError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return FailureClassification(is_transient=True, reason=reason)

    # Unknown exceptions are retried up to WORKER_MAX_ATTEMPTS, never infinitely.
    return FailureClassification(is_transient=True, reason=reason)


def compute_retry_delay_seconds(
    attempt_count: int,
    base_delay_seconds: float,
    max_delay_seconds: float,
) -> float:
    """Compute bounded exponential backoff delay in seconds for the next retry."""
    exponent = max(0, attempt_count - 1)
    delay = base_delay_seconds * (2**exponent)
    return float(min(max_delay_seconds, delay))
