"""Application configuration using Pydantic Settings v2."""

from functools import lru_cache
from typing import Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """DevGuide application configuration loaded from environment and optional .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = Field(default=8000, ge=1, le=65535)
    SUPABASE_DB_URL: Optional[str] = None
    DB_POOL_MAX_SIZE: int = Field(default=8, ge=1)
    SUPABASE_URL: Optional[str] = None
    SUPABASE_SERVICE_ROLE_KEY: Optional[str] = None
    SUPABASE_STORAGE_BUCKET: str = "devguide-documents"
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-001"
    GEMINI_CHAT_MODEL: str = "gemini-3.5-flash-lite"
    CHUNK_SIZE: int = Field(default=1000, gt=0)
    CHUNK_OVERLAP: int = Field(default=150, ge=0)
    EMBEDDING_BATCH_SIZE: int = Field(default=64, gt=0)
    DEFAULT_TOP_K: int = Field(default=5, ge=1)
    MAX_TOP_K: int = Field(default=10, ge=1, le=10)
    MAX_COSINE_DISTANCE: float = Field(default=0.70, ge=0.0, le=2.0)
    MAX_UPLOAD_MB: int = Field(default=10, gt=0)
    MAX_CONTEXT_CHARS: int = Field(default=12000, gt=0)
    STORAGE_REQUEST_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.0)
    UPLOAD_RECOVERY_GRACE_PERIOD_SECONDS: float = Field(default=120.0, gt=0.0)
    UPLOAD_RECOVERY_BATCH_SIZE: int = Field(default=10, ge=1)

    # Asynchronous ingestion worker settings
    WORKER_CONCURRENCY: int = Field(default=2, ge=1)
    WORKER_CHANNEL_CAPACITY: int = Field(default=4, ge=1)
    WORKER_RECOVERY_INTERVAL_SECONDS: float = Field(default=30.0, gt=0.0)
    WORKER_LEASE_DURATION_SECONDS: int = Field(default=120, ge=5)
    WORKER_LEASE_RENEWAL_INTERVAL_SECONDS: Optional[float] = Field(default=None, gt=0.0)
    WORKER_MAX_ATTEMPTS: int = Field(default=3, ge=1)
    WORKER_RETRY_BASE_DELAY_SECONDS: float = Field(default=5.0, gt=0.0)
    WORKER_RETRY_MAX_DELAY_SECONDS: float = Field(default=60.0, gt=0.0)
    WORKER_SHUTDOWN_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.0)

    @property
    def effective_lease_renewal_interval_seconds(self) -> float:
        """Resolved interval for periodic lease renewal during long-running jobs."""
        if self.WORKER_LEASE_RENEWAL_INTERVAL_SECONDS is not None:
            return self.WORKER_LEASE_RENEWAL_INTERVAL_SECONDS
        return min(30.0, max(0.5, self.WORKER_LEASE_DURATION_SECONDS / 4.0))

    @property
    def effective_upload_heartbeat_interval_seconds(self) -> float:
        """Resolved interval for upload reservation heartbeat, comfortably below grace period."""
        return min(30.0, max(0.05, self.UPLOAD_RECOVERY_GRACE_PERIOD_SECONDS / 4.0))

    @field_validator("APP_HOST")
    @classmethod
    def validate_app_host(cls, v: str) -> str:
        """Ensure APP_HOST is not empty or whitespace-only."""
        if not v or not v.strip():
            raise ValueError("APP_HOST must not be empty")
        return v

    @field_validator("SUPABASE_DB_URL", "SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY")
    @classmethod
    def normalize_optional_secret_or_url(cls, v: Optional[str]) -> Optional[str]:
        """Normalize empty or whitespace-only optional URL/key strings to None."""
        if v is None:
            return None
        stripped = v.strip()
        return stripped if stripped else None

    @field_validator("SUPABASE_STORAGE_BUCKET")
    @classmethod
    def validate_supabase_storage_bucket(cls, v: str) -> str:
        """Ensure SUPABASE_STORAGE_BUCKET is non-empty and trimmed."""
        if not v or not v.strip():
            raise ValueError("SUPABASE_STORAGE_BUCKET must not be empty")
        return v.strip()

    @model_validator(mode="after")
    def validate_relationships(self) -> "Settings":
        """Validate interdependent field relationships."""
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.CHUNK_OVERLAP}) must be strictly smaller than CHUNK_SIZE ({self.CHUNK_SIZE})"
            )
        if self.DEFAULT_TOP_K > self.MAX_TOP_K:
            raise ValueError(
                f"DEFAULT_TOP_K ({self.DEFAULT_TOP_K}) must be between 1 and MAX_TOP_K ({self.MAX_TOP_K})"
            )
        if (
            self.WORKER_LEASE_RENEWAL_INTERVAL_SECONDS is not None
            and self.WORKER_LEASE_RENEWAL_INTERVAL_SECONDS >= self.WORKER_LEASE_DURATION_SECONDS
        ):
            raise ValueError(
                "WORKER_LEASE_RENEWAL_INTERVAL_SECONDS must be strictly smaller than WORKER_LEASE_DURATION_SECONDS"
            )
        if self.WORKER_RETRY_MAX_DELAY_SECONDS < self.WORKER_RETRY_BASE_DELAY_SECONDS:
            raise ValueError(
                "WORKER_RETRY_MAX_DELAY_SECONDS must be greater than or equal to WORKER_RETRY_BASE_DELAY_SECONDS"
            )
        if self.UPLOAD_RECOVERY_GRACE_PERIOD_SECONDS <= self.STORAGE_REQUEST_TIMEOUT_SECONDS:
            raise ValueError(
                "UPLOAD_RECOVERY_GRACE_PERIOD_SECONDS must be strictly greater than STORAGE_REQUEST_TIMEOUT_SECONDS"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
