"""Shared Gemini Developer API client and safe error translation helpers."""

import logging
from typing import Any, Optional

from google import genai
from google.genai import errors as genai_errors

from app.core.config import Settings, get_settings

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

try:
    import httpx2
except ImportError:  # pragma: no cover
    httpx2 = None  # type: ignore[assignment]


def _collect_exception_types(*names: str) -> tuple[type[BaseException], ...]:
    """Collect available transport exception classes from httpx and httpx2."""
    found: list[type[BaseException]] = []
    for mod in (httpx, httpx2):
        if mod is None:
            continue
        for name in names:
            cls = getattr(mod, name, None)
            if isinstance(cls, type) and issubclass(cls, BaseException):
                found.append(cls)
    return tuple(found)


_TIMEOUT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    TimeoutError,
    *_collect_exception_types("TimeoutException"),
)

_CONNECTION_EXCEPTIONS: tuple[type[BaseException], ...] = (
    ConnectionError,
    *_collect_exception_types("ConnectError", "NetworkError", "RemoteProtocolError"),
)


def build_gemini_client(
    explicit_api_key: Optional[str],
    settings: Optional[Settings],
    missing_key_error_cls: type[Exception],
    operation_label: str,
) -> genai.Client:
    """Resolve GEMINI_API_KEY lazily and instantiate a Gemini Developer API client."""
    key = explicit_api_key
    if not key:
        resolved_settings = settings if settings is not None else get_settings()
        key = resolved_settings.GEMINI_API_KEY

    if not key or not key.strip():
        raise missing_key_error_cls(
            f"GEMINI_API_KEY is not set or empty. A valid API key is required to perform {operation_label}."
        )

    return genai.Client(api_key=key.strip())


def _is_authentication_api_error(exc: genai_errors.APIError) -> bool:
    """Determine whether a Gemini APIError represents an authentication/authorization failure."""
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    message = str(getattr(exc, "message", "") or "").lower()

    if code in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
        return True

    if code == 400:
        if "api_key_invalid" in message or "api key not valid" in message:
            return True
        details = getattr(exc, "details", None)
        if isinstance(details, dict):
            error_obj = details.get("error", details)
            if isinstance(error_obj, dict):
                for item in error_obj.get("details", []) or []:
                    if isinstance(item, dict) and item.get("reason") == "API_KEY_INVALID":
                        return True

    return False


def translate_gemini_error(
    exc: Exception,
    *,
    operation: str,
    auth_error_cls: type[Exception],
    provider_error_cls: type[Exception],
    logger: logging.Logger,
) -> Exception:
    """Translate Gemini SDK or transport exceptions into safe domain errors without leaking secrets."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "").upper()

        if _is_authentication_api_error(exc):
            logger.error("Gemini authentication error: %s (code=%s)", type(exc).__name__, code)
            return auth_error_cls(
                "Gemini authentication failed: invalid or unauthorized API key"
            )

        if code == 429 or status == "RESOURCE_EXHAUSTED":
            logger.error("Gemini rate limit error: %s", type(exc).__name__)
            return provider_error_cls(
                f"Gemini rate limit exceeded during {operation}"
            )

        if code in (408, 504) or status == "DEADLINE_EXCEEDED":
            logger.error("Gemini timeout error: %s (code=%s)", type(exc).__name__, code)
            return provider_error_cls(
                f"Gemini API request timed out during {operation}"
            )

        status_code: Any = code if code else "error"
        logger.error("Gemini status error: %s (status=%s)", type(exc).__name__, status_code)
        return provider_error_cls(
            f"Gemini API returned status code {status_code} during {operation}"
        )

    if isinstance(exc, genai_errors.UnknownApiResponseError):
        logger.error("Gemini unreadable response error: %s", type(exc).__name__)
        return provider_error_cls(
            f"Gemini API returned an unreadable response during {operation}"
        )

    if isinstance(exc, _TIMEOUT_EXCEPTIONS):
        logger.error("Gemini timeout error: %s", type(exc).__name__)
        return provider_error_cls(
            f"Gemini API request timed out during {operation}"
        )

    if isinstance(exc, _CONNECTION_EXCEPTIONS):
        logger.error("Gemini connection error: %s", type(exc).__name__)
        return provider_error_cls(
            f"Failed to connect to Gemini API during {operation}"
        )

    logger.error("Unexpected error in Gemini client: %s", type(exc).__name__)
    return provider_error_cls(
        f"Unexpected error during {operation}: {type(exc).__name__}"
    )
