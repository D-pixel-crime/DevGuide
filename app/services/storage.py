"""Supabase Storage adapter for retaining and removing original uploaded documents."""

import math
import pathlib
import re
import unicodedata
import uuid
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
from storage3.utils import StorageException
from supabase import Client, ClientOptions, create_client

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger("app.services.storage")

_CONTENT_TYPE_BY_FILE_TYPE: dict[str, str] = {
    "pdf": "application/pdf",
    "md": "text/markdown",
    "txt": "text/plain",
}

_SAFE_OBJECT_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


_DEFINITIVE_UPLOAD_REJECTION_STATUSES: frozenset[int] = frozenset(
    {400, 401, 403, 404, 413, 415, 422}
)


def _is_definitive_upload_rejection(status_code: Any) -> bool:
    """Return True if an HTTP status code from Storage definitively rejected storing the object."""
    if status_code is None or isinstance(status_code, bool):
        return False
    try:
        numeric = int(status_code)
    except (TypeError, ValueError):
        return False
    return numeric in _DEFINITIVE_UPLOAD_REJECTION_STATUSES


class StorageError(Exception):
    """Base exception for Supabase Storage operations."""


class StorageConfigurationError(StorageError, ValueError):
    """Raised when SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, or bucket config is missing or invalid."""


class StorageConnectionError(StorageError):
    """Raised when Supabase Storage cannot be reached or times out."""


class StorageUploadError(StorageError):
    """Raised when uploading an object to Supabase Storage fails."""

    def __init__(
        self,
        message: str = "Supabase Storage upload failed",
        *,
        status_code: Optional[int | str] = None,
        is_definitive: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.is_definitive = is_definitive


class StorageDownloadError(StorageError):
    """Raised when downloading an object from Supabase Storage fails."""


class StorageObjectNotFoundError(StorageDownloadError):
    """Raised when the requested object does not exist in Supabase Storage."""


class StorageDeletionError(StorageError):
    """Raised when deleting an object from Supabase Storage fails."""


def content_type_for_file_type(file_type: str) -> str:
    """Return canonical MIME content-type for a normalized supported file extension."""
    return _CONTENT_TYPE_BY_FILE_TYPE.get(file_type.lower(), "application/octet-stream")


def sanitize_storage_filename(filename: str) -> str:
    """Derive a safe ASCII object filename segment from an uploaded filename.

    Rejects empty strings, control characters, path separators, colons, and traversal
    tokens, and replaces characters outside [A-Za-z0-9._-] with underscores so the
    resulting key segment is strictly server-controlled.
    """
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Filename must be a non-empty string")
    if any(unicodedata.category(ch) == "Cc" for ch in filename):
        raise ValueError("Filename contains invalid control characters")
    if "/" in filename or "\\" in filename or ".." in filename or ":" in filename:
        raise ValueError("Filename contains disallowed path characters")

    clean_name = filename.strip()
    if clean_name.startswith("."):
        raise ValueError("Hidden or extension-only filenames are not allowed")

    parsed = pathlib.PurePath(clean_name)
    ext = parsed.suffix.lower()
    if ext not in {".pdf", ".md", ".txt"}:
        raise ValueError(f"Unsupported file extension for storage path: {ext!r}")

    sanitized_stem = _SAFE_OBJECT_SEGMENT_RE.sub("_", parsed.stem).strip("._")
    if not sanitized_stem:
        sanitized_stem = "document"

    max_stem_len = 255 - len(ext)
    if len(sanitized_stem) > max_stem_len:
        sanitized_stem = sanitized_stem[:max_stem_len]

    return f"{sanitized_stem}{ext}"


def build_storage_path(document_id: str | uuid.UUID, filename: str) -> str:
    """Construct server-generated storage object path '<document_uuid>/<safe_filename>'."""
    if isinstance(document_id, uuid.UUID):
        canonical_id = str(document_id)
    elif isinstance(document_id, str) and document_id.strip():
        canonical_id = str(uuid.UUID(document_id.strip()))
    else:
        raise ValueError("document_id must be a valid UUID")

    safe_filename = sanitize_storage_filename(filename)
    return f"{canonical_id}/{safe_filename}"


def _validate_storage_path(storage_path: str) -> str:
    """Validate a storage object path before sending it to Supabase Storage."""
    if not isinstance(storage_path, str) or not storage_path.strip():
        raise ValueError("storage_path must be a non-empty string")
    cleaned = storage_path.strip()
    if cleaned.startswith("/") or "\\" in cleaned or ".." in cleaned:
        raise ValueError("storage_path contains invalid path characters")
    return cleaned


class SupabaseStorageAdapter:
    """Injectable adapter isolating the official Supabase Python client for private Storage."""

    def __init__(
        self,
        supabase_url: Optional[str] = None,
        service_role_key: Optional[str] = None,
        bucket: Optional[str] = None,
        client: Optional[Any] = None,
        settings: Optional[Settings] = None,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        self._explicit_url = supabase_url
        self._explicit_service_role_key = service_role_key
        self._explicit_bucket = bucket
        self._client = client
        self._settings = settings
        self._explicit_timeout_seconds = timeout_seconds

    def _resolve_settings(self) -> Settings:
        return self._settings if self._settings is not None else get_settings()

    @property
    def timeout_seconds(self) -> float:
        """Configured per-request Storage HTTP timeout in seconds."""
        raw = self._explicit_timeout_seconds
        if raw is None:
            raw = self._resolve_settings().STORAGE_REQUEST_TIMEOUT_SECONDS
        if raw <= 0:
            raise StorageConfigurationError("STORAGE_REQUEST_TIMEOUT_SECONDS must be positive")
        return float(raw)

    @property
    def supabase_url(self) -> Optional[str]:
        """Resolved Supabase project URL (never logged with credentials)."""
        raw = self._explicit_url
        if raw is None:
            raw = self._resolve_settings().SUPABASE_URL
        if raw is None:
            return None
        stripped = raw.strip()
        return stripped if stripped else None

    @property
    def bucket(self) -> str:
        """Resolved private Supabase Storage bucket name."""
        raw = self._explicit_bucket
        if raw is None:
            raw = self._resolve_settings().SUPABASE_STORAGE_BUCKET
        stripped = raw.strip() if raw else ""
        if not stripped:
            raise StorageConfigurationError("SUPABASE_STORAGE_BUCKET must not be empty")
        return stripped

    def _resolve_service_role_key(self) -> Optional[str]:
        raw = self._explicit_service_role_key
        if raw is None:
            raw = self._resolve_settings().SUPABASE_SERVICE_ROLE_KEY
        if raw is None:
            return None
        stripped = raw.strip()
        return stripped if stripped else None

    def _get_client(self) -> Any:
        """Lazily construct the official Supabase client without probing at startup."""
        if self._client is not None:
            return self._client

        url = self.supabase_url
        if not url:
            raise StorageConfigurationError(
                "SUPABASE_URL is not configured. Set SUPABASE_URL before performing Storage operations."
            )
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc or not parsed.hostname:
            raise StorageConfigurationError(
                "SUPABASE_URL must be a valid https URL"
            )

        key = self._resolve_service_role_key()
        if not key:
            raise StorageConfigurationError(
                "SUPABASE_SERVICE_ROLE_KEY is not configured. Set SUPABASE_SERVICE_ROLE_KEY before performing Storage operations."
            )

        timeout = self.timeout_seconds
        http_client = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            http2=True,
        )
        options = ClientOptions(
            httpx_client=http_client,
            storage_client_timeout=max(1, int(math.ceil(timeout))),
        )
        self._client = create_client(url, key, options=options)
        return self._client

    def _translate_storage_error(
        self,
        exc: Exception,
        *,
        operation: str,
        bucket_name: str,
        storage_path: str,
        action_label: str,
    ) -> StorageError:
        """Translate transport or Supabase Storage exceptions into safe domain errors."""
        if isinstance(
            exc,
            (
                httpx.TimeoutException,
                TimeoutError,
                httpx.ConnectError,
                httpx.NetworkError,
                ConnectionError,
            ),
        ):
            logger.error(
                "Supabase Storage connection failure (bucket=%s, storage_path=%s, operation=%s): %s",
                bucket_name,
                storage_path,
                operation,
                type(exc).__name__,
            )
            return StorageConnectionError(
                f"Failed to connect to Supabase Storage during {action_label}"
            )

        if isinstance(exc, StorageException):
            status_code = getattr(exc, "status", None)
            err_code = str(getattr(exc, "code", "") or "").lower()
            logger.error(
                "Supabase Storage %s error (bucket=%s, storage_path=%s, operation=%s, status=%s): %s",
                action_label,
                bucket_name,
                storage_path,
                operation,
                status_code,
                type(exc).__name__,
            )
            if operation == "upload":
                return StorageUploadError(
                    "Supabase Storage rejected document upload",
                    status_code=status_code,
                    is_definitive=_is_definitive_upload_rejection(status_code),
                )
            if str(status_code) == "404" or "not_found" in err_code:
                return StorageObjectNotFoundError(
                    "Stored document object was not found in Supabase Storage"
                )
            if operation == "download":
                return StorageDownloadError("Supabase Storage rejected document download")
            return StorageDeletionError("Supabase Storage rejected object deletion")

        logger.error(
            "Unexpected Supabase Storage %s failure (bucket=%s, storage_path=%s, operation=%s): %s",
            action_label,
            bucket_name,
            storage_path,
            operation,
            type(exc).__name__,
        )
        if operation == "upload":
            return StorageUploadError("Unexpected error during Supabase Storage upload")
        if operation == "download":
            return StorageDownloadError("Unexpected error during Supabase Storage download")
        return StorageDeletionError("Unexpected error during Supabase Storage deletion")

    def upload_bytes(
        self,
        storage_path: str,
        content: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Upload raw document bytes to the configured private Supabase Storage bucket."""
        validated_path = _validate_storage_path(storage_path)
        if not isinstance(content, bytes) or len(content) == 0:
            raise ValueError("content must be non-empty bytes")

        bucket_name = self.bucket
        client: Client | Any = self._get_client()

        logger.info(
            "Uploading document object to Supabase Storage (bucket=%s, storage_path=%s, operation=upload)",
            bucket_name,
            validated_path,
        )

        try:
            client.storage.from_(bucket_name).upload(
                path=validated_path,
                file=content,
                file_options={
                    "content-type": content_type,
                    "upsert": "false",
                },
            )
        except StorageConfigurationError:
            raise
        except Exception as exc:
            raise self._translate_storage_error(
                exc,
                operation="upload",
                bucket_name=bucket_name,
                storage_path=validated_path,
                action_label="upload",
            ) from exc

        return validated_path

    def download_bytes(self, storage_path: str) -> bytes:
        """Download raw document bytes from the configured private Supabase Storage bucket."""
        validated_path = _validate_storage_path(storage_path)
        bucket_name = self.bucket
        client: Client | Any = self._get_client()

        logger.info(
            "Downloading document object from Supabase Storage (bucket=%s, storage_path=%s, operation=download)",
            bucket_name,
            validated_path,
        )

        try:
            data = client.storage.from_(bucket_name).download(validated_path)
        except StorageConfigurationError:
            raise
        except Exception as exc:
            raise self._translate_storage_error(
                exc,
                operation="download",
                bucket_name=bucket_name,
                storage_path=validated_path,
                action_label="download",
            ) from exc

        if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
            raise StorageDownloadError("Supabase Storage returned empty document bytes")
        return bytes(data)

    def delete_object(self, storage_path: str) -> None:
        """Remove an object from the configured private Supabase Storage bucket."""
        validated_path = _validate_storage_path(storage_path)
        bucket_name = self.bucket
        client: Client | Any = self._get_client()

        logger.info(
            "Deleting document object from Supabase Storage (bucket=%s, storage_path=%s, operation=remove)",
            bucket_name,
            validated_path,
        )

        try:
            client.storage.from_(bucket_name).remove([validated_path])
        except StorageConfigurationError:
            raise
        except Exception as exc:
            raise self._translate_storage_error(
                exc,
                operation="remove",
                bucket_name=bucket_name,
                storage_path=validated_path,
                action_label="deletion",
            ) from exc
