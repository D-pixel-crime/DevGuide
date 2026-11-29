"""Gemini embedding adapter with batched processing, L2 normalization, and strict validation."""

import math
from collections.abc import Sequence
from typing import Any, Optional

from google.genai import types

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.services._gemini import build_gemini_client, translate_gemini_error

logger = get_logger("app.services.embedding")

EMBEDDING_DIMENSIONS: int = 1536
TASK_TYPE_DOCUMENT: str = "RETRIEVAL_DOCUMENT"
TASK_TYPE_QUERY: str = "RETRIEVAL_QUERY"


class EmbeddingError(Exception):
    """Base exception for all embedding adapter errors."""


class MissingApiKeyError(EmbeddingError, ValueError):
    """Raised when GEMINI_API_KEY is missing or empty upon invoking an embedding operation."""


class EmbeddingAuthenticationError(EmbeddingError):
    """Raised when the upstream provider rejects authentication (e.g. invalid API key)."""


class EmbeddingProviderError(EmbeddingError):
    """Raised when the upstream provider fails (rate limits, timeouts, server errors)."""


class InvalidEmbeddingResponseError(EmbeddingError, ValueError):
    """Raised when provider output is malformed, has wrong dimensions, or contains non-finite numbers."""


class GeminiEmbeddingAdapter:
    """Injectable adapter isolating the official Google GenAI Python SDK for embeddings.

    Implements batched embedding generation using gemini-embedding-001 at 1536 dimensions,
    explicit task types (RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY), manual L2 normalization,
    strict vector validation, and safe error handling without logging sensitive data.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        batch_size: Optional[int] = None,
        dimensions: Optional[int] = None,
        client: Optional[Any] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        """Initialize adapter without requiring GEMINI_API_KEY at startup.

        Args:
            api_key: Optional explicit Gemini API key.
            model: Optional model name (defaults to Settings.GEMINI_EMBEDDING_MODEL).
            batch_size: Optional batch size (defaults to Settings.EMBEDDING_BATCH_SIZE).
            dimensions: Fixed output embedding dimensionality (must be 1536).
            client: Optional injectable client double for testing.
            settings: Optional Settings instance.
        """
        if dimensions is not None and dimensions != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Embedding dimensions must be {EMBEDDING_DIMENSIONS}, got {dimensions}"
            )

        self._explicit_api_key = api_key
        self._model = model
        self._batch_size = batch_size
        self._dimensions = EMBEDDING_DIMENSIONS
        self._client = client
        self._settings = settings

    @property
    def model(self) -> str:
        """Resolved embedding model name."""
        if self._model is not None:
            return self._model
        settings = self._settings if self._settings is not None else get_settings()
        return settings.GEMINI_EMBEDDING_MODEL

    @property
    def batch_size(self) -> int:
        """Resolved embedding batch size."""
        if self._batch_size is not None:
            return self._batch_size
        settings = self._settings if self._settings is not None else get_settings()
        return settings.EMBEDDING_BATCH_SIZE

    @property
    def dimensions(self) -> int:
        """Fixed output embedding dimensionality (1536)."""
        return self._dimensions

    def _get_client(self) -> Any:
        """Resolve or lazily initialize the Gemini client.

        Raises:
            MissingApiKeyError: If no client was injected and GEMINI_API_KEY is missing or empty.
        """
        if self._client is not None:
            return self._client

        self._client = build_gemini_client(
            explicit_api_key=self._explicit_api_key,
            settings=self._settings,
            missing_key_error_cls=MissingApiKeyError,
            operation_label="embedding operations",
        )
        return self._client

    def _validate_and_normalize_vector(self, raw_values: Any, item_idx: int) -> list[float]:
        """Validate vector type, length (1536), finite numbers, and apply manual L2 normalization."""
        if raw_values is None:
            raise InvalidEmbeddingResponseError(
                f"Missing embedding vector at item index {item_idx}"
            )

        if not isinstance(raw_values, (list, tuple)):
            raise InvalidEmbeddingResponseError(
                f"Embedding vector at item index {item_idx} must be a list or tuple, got {type(raw_values).__name__}"
            )

        if len(raw_values) == 0:
            raise InvalidEmbeddingResponseError(
                f"Embedding vector at item index {item_idx} is empty"
            )

        if len(raw_values) != self._dimensions:
            raise InvalidEmbeddingResponseError(
                f"Embedding vector at item index {item_idx} has dimension {len(raw_values)}, "
                f"expected {self._dimensions}"
            )

        vector: list[float] = []
        for elem_idx, val in enumerate(raw_values):
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise InvalidEmbeddingResponseError(
                    f"Embedding vector at item {item_idx}, element {elem_idx} contains non-finite or non-numeric value"
                )
            vector.append(float(val))

        norm = math.hypot(*vector)
        if not math.isfinite(norm) or norm <= 0.0:
            raise InvalidEmbeddingResponseError(
                f"Embedding vector at item index {item_idx} has zero or non-finite L2 norm"
            )

        return [val / norm for val in vector]

    def _embed_with_task_type(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        """Generate normalized 1536-dim embeddings for texts using the specified Gemini task type."""
        if texts is None:
            raise ValueError("texts sequence must not be None")

        if len(texts) == 0:
            return []

        for idx, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(
                    f"Item at index {idx} must be a string, got {type(text).__name__}"
                )
            if not text.strip():
                raise ValueError(
                    f"Item at index {idx} must not be empty or whitespace-only"
                )

        batch_size = self.batch_size
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        client = self._get_client()
        model_name = self.model
        total_texts = len(texts)
        num_batches = math.ceil(total_texts / batch_size)

        logger.info(
            "Generating embeddings for %d texts in %d batches (model=%s, task_type=%s, dims=%d, batch_size=%d)",
            total_texts,
            num_batches,
            model_name,
            task_type,
            self._dimensions,
            batch_size,
        )

        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dimensions,
        )
        all_vectors: list[list[float]] = []

        for start_idx in range(0, total_texts, batch_size):
            batch_texts = list(texts[start_idx : start_idx + batch_size])
            try:
                response = client.models.embed_content(
                    model=model_name,
                    contents=batch_texts,
                    config=config,
                )
            except Exception as exc:
                raise translate_gemini_error(
                    exc,
                    operation="embedding generation",
                    auth_error_cls=EmbeddingAuthenticationError,
                    provider_error_cls=EmbeddingProviderError,
                    logger=logger,
                ) from exc

            raw_embeddings = None
            if response is not None:
                if hasattr(response, "embeddings"):
                    raw_embeddings = response.embeddings
                elif isinstance(response, dict) and "embeddings" in response:
                    raw_embeddings = response["embeddings"]

            if raw_embeddings is None:
                raise InvalidEmbeddingResponseError(
                    "Gemini embedding response is missing the 'embeddings' field or is None"
                )

            embedding_items = list(raw_embeddings)
            if len(embedding_items) != len(batch_texts):
                raise InvalidEmbeddingResponseError(
                    f"Embedding batch count mismatch: expected {len(batch_texts)} items, received {len(embedding_items)}"
                )

            for item_idx, item in enumerate(embedding_items):
                raw_values = (
                    item.values
                    if hasattr(item, "values")
                    else (item.get("values") if isinstance(item, dict) else None)
                )
                all_vectors.append(self._validate_and_normalize_vector(raw_values, item_idx))

        if len(all_vectors) != total_texts:
            raise InvalidEmbeddingResponseError(
                f"Total embedding count mismatch: expected {total_texts}, produced {len(all_vectors)}"
            )

        return all_vectors

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized 1536-dim document embeddings using RETRIEVAL_DOCUMENT.

        Preserves exact input/output order, validates finite float vectors of length 1536,
        L2-normalizes each vector, and guarantees one vector per input item.
        """
        return self._embed_with_task_type(texts=texts, task_type=TASK_TYPE_DOCUMENT)

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized 1536-dim query embedding using RETRIEVAL_QUERY.

        Args:
            query: Non-empty query string.

        Returns:
            L2-normalized 1536-dimensional float vector.

        Raises:
            TypeError: If query is not a string.
            ValueError: If query is empty or whitespace-only.
        """
        if not isinstance(query, str):
            raise TypeError(f"query must be a string, got {type(query).__name__}")
        if not query.strip():
            raise ValueError("query must not be empty or whitespace-only")

        vectors = self._embed_with_task_type(texts=[query], task_type=TASK_TYPE_QUERY)
        return vectors[0]
