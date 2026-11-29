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
    DB_POOL_MAX_SIZE: int = Field(default=5, ge=1)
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
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
