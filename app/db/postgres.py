"""PostgreSQL connection pool and pgvector adapter management for DevGuide."""

import contextlib
import threading
from collections.abc import Iterator
from typing import Any, Optional

import psycopg
from pgvector.psycopg import register_vector
from pgvector.psycopg.vector import register_vector_info
from psycopg.rows import dict_row
from psycopg.types import TypeInfo
from psycopg_pool import ConnectionPool, PoolTimeout

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger("app.db.postgres")


class DatabaseError(Exception):
    """Base exception for PostgreSQL database errors."""


class DatabaseConfigurationError(DatabaseError):
    """Raised when SUPABASE_DB_URL is missing or invalid at runtime."""


class DatabaseConnectionError(DatabaseError):
    """Raised when PostgreSQL cannot be reached or pool acquisition times out."""


class DatabaseStorageError(DatabaseError):
    """Raised when a PostgreSQL query or transaction fails."""


def configure_pgvector_connection(conn: psycopg.Connection[Any]) -> None:
    """Register pgvector adapters on a pooled psycopg connection.

    Supports both standard search_path setups (including Supabase's default
    `public, extensions`) and connections where `extensions` is not on search_path.
    """
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        info = TypeInfo.fetch(conn, "extensions.vector")
        if info is None:
            raise
        register_vector_info(conn, info)


class PostgresDatabase:
    """Manages a shared synchronous psycopg_pool ConnectionPool for PostgreSQL + pgvector.

    Designed for a long-running local FastAPI process connecting to hosted Supabase
    PostgreSQL (Session mode pooler or Direct connection), with prepare_threshold=None
    so it also operates safely if pointed at a Transaction mode pooler.
    """

    def __init__(
        self,
        db_url: Optional[str] = None,
        max_size: Optional[int] = None,
        settings: Optional[Settings] = None,
        pool: Optional[Any] = None,
        open_timeout: float = 5.0,
    ) -> None:
        self._explicit_db_url = db_url
        self._explicit_max_size = max_size
        self._settings = settings
        self._pool = pool
        self._injected_pool = pool is not None
        self._open_timeout = open_timeout
        self._lock = threading.Lock()
        if pool is not None:
            pool_unopened = bool(
                getattr(pool, "closed", False) and not getattr(pool, "_opened", True)
            )
            self._opened = not pool_unopened
        else:
            self._opened = False
        self._closed = False

    def _resolve_settings(self) -> Settings:
        return self._settings if self._settings is not None else get_settings()

    @property
    def db_url(self) -> Optional[str]:
        """Resolved connection URL (never logged)."""
        raw = self._explicit_db_url
        if raw is None:
            raw = self._resolve_settings().SUPABASE_DB_URL
        if raw is None:
            return None
        stripped = raw.strip()
        return stripped if stripped else None

    @property
    def max_size(self) -> int:
        """Configured maximum connection pool size."""
        if self._explicit_max_size is not None:
            return self._explicit_max_size
        return self._resolve_settings().DB_POOL_MAX_SIZE

    @property
    def is_configured(self) -> bool:
        """Whether a PostgreSQL connection URL (or injected test pool) is available."""
        return self._pool is not None or self.db_url is not None

    def _build_pool(self) -> ConnectionPool[Any]:
        conninfo = self.db_url
        if not conninfo:
            raise DatabaseConfigurationError(
                "SUPABASE_DB_URL is not configured. Set SUPABASE_DB_URL before accessing the database."
            )

        pool_max = self.max_size
        if pool_max < 1:
            raise DatabaseConfigurationError(
                f"DB_POOL_MAX_SIZE must be at least 1, got {pool_max}"
            )

        return ConnectionPool(
            conninfo=conninfo,
            min_size=1,
            max_size=pool_max,
            open=False,
            configure=configure_pgvector_connection,
            kwargs={
                # Enforce TLS and disable auto-prepared statements for Supabase pooler compatibility
                "sslmode": "require",
                "prepare_threshold": None,
                "row_factory": dict_row,
            },
            timeout=self._open_timeout,
        )

    @staticmethod
    def _is_pool_permanently_closed(pool: Any) -> bool:
        """Return True if a ConnectionPool has already been opened and closed."""
        return bool(getattr(pool, "closed", False) and getattr(pool, "_opened", False))

    def open(self) -> None:
        """Initialize and open the shared connection pool without blocking on startup."""
        with self._lock:
            if self._opened and not self._closed:
                if self._pool is not None and not self._is_pool_permanently_closed(self._pool):
                    return
                self._opened = False
                self._closed = True

            if self._pool is not None and (
                self._closed or self._is_pool_permanently_closed(self._pool)
            ):
                if self._injected_pool:
                    raise DatabaseConnectionError("PostgreSQL connection pool is closed")
                self._pool = None

            if self._pool is None:
                self._pool = self._build_pool()

            try:
                if hasattr(self._pool, "open"):
                    self._pool.open(wait=False)
                self._opened = True
                self._closed = False
                logger.info(
                    "PostgreSQL connection pool opened (max_size=%d)",
                    self.max_size,
                )
            except (DatabaseConfigurationError, DatabaseConnectionError):
                if (
                    not self._injected_pool
                    and self._pool is not None
                    and self._is_pool_permanently_closed(self._pool)
                ):
                    self._pool = None
                self._opened = False
                raise
            except (psycopg.OperationalError, PoolTimeout) as exc:
                if (
                    not self._injected_pool
                    and self._pool is not None
                    and self._is_pool_permanently_closed(self._pool)
                ):
                    self._pool = None
                self._opened = False
                logger.error(
                    "PostgreSQL connection pool failed to open: %s",
                    type(exc).__name__,
                )
                raise DatabaseConnectionError(
                    "PostgreSQL database is unavailable"
                ) from exc
            except Exception as exc:
                if (
                    not self._injected_pool
                    and self._pool is not None
                    and self._is_pool_permanently_closed(self._pool)
                ):
                    self._pool = None
                self._opened = False
                logger.error(
                    "Unexpected error opening PostgreSQL connection pool: %s",
                    type(exc).__name__,
                )
                raise DatabaseConnectionError(
                    "PostgreSQL database connection initialization failed"
                ) from exc

    def close(self) -> None:
        """Close the shared connection pool if initialized."""
        with self._lock:
            if self._pool is not None and not self._closed:
                try:
                    if hasattr(self._pool, "close"):
                        self._pool.close(timeout=5.0)
                    logger.info("PostgreSQL connection pool closed")
                except Exception as exc:
                    logger.error(
                        "Error closing PostgreSQL connection pool: %s",
                        type(exc).__name__,
                    )
                finally:
                    self._closed = True
                    self._opened = False
                    if not self._injected_pool:
                        self._pool = None

    def _get_open_pool(self) -> Any:
        if not self._opened or self._closed or self._pool is None:
            self.open()
        return self._pool

    @contextlib.contextmanager
    def connection(self) -> Iterator[Any]:
        """Acquire a connection from the shared pool.

        Translates pool acquisition timeouts and connection-level OperationalError
        failures into DatabaseConnectionError. SQL errors (such as UniqueViolation)
        propagate to the repository layer for domain-specific handling.
        """
        pool = self._get_open_pool()
        try:
            with pool.connection() as conn:
                try:
                    yield conn
                except psycopg.OperationalError as exc:
                    logger.error("PostgreSQL connection failure: %s", type(exc).__name__)
                    raise DatabaseConnectionError("PostgreSQL database is unavailable") from exc
        except (DatabaseConfigurationError, DatabaseConnectionError, DatabaseStorageError):
            raise
        except (psycopg.OperationalError, PoolTimeout) as exc:
            logger.error("PostgreSQL connection failure: %s", type(exc).__name__)
            raise DatabaseConnectionError("PostgreSQL database is unavailable") from exc

    @contextlib.contextmanager
    def transaction(self) -> Iterator[Any]:
        """Acquire a pooled connection inside an explicit database transaction."""
        with self.connection() as conn:
            with conn.transaction():
                yield conn

    def check_readiness(self) -> str:
        """Verify PostgreSQL connectivity using a cheap SELECT 1 query.

        Returns:
            'ok': Connection succeeded and SELECT 1 returned 1.
            'not_initialized': SUPABASE_DB_URL is not configured.
            'error': Connection or query failed.
        """
        if not self.is_configured:
            return "not_initialized"

        try:
            with self.connection() as conn:
                row = conn.execute("SELECT 1 AS ok;").fetchone()
                if row is None:
                    return "error"
                if isinstance(row, dict):
                    val = row.get("ok")
                    if val is None and row:
                        val = next(iter(row.values()))
                    return "ok" if val == 1 else "error"
                return "ok" if row[0] == 1 else "error"
        except Exception as exc:
            logger.error("PostgreSQL readiness check failed: %s", type(exc).__name__)
            return "error"


def check_postgres_readiness(
    db: Optional[PostgresDatabase] = None,
    db_url: Optional[str] = None,
    max_size: Optional[int] = None,
) -> str:
    """Verify PostgreSQL availability using a cheap SELECT 1 query."""
    if db is not None:
        return db.check_readiness()

    temp_db = PostgresDatabase(db_url=db_url, max_size=max_size)
    if not temp_db.is_configured:
        return "not_initialized"
    try:
        return temp_db.check_readiness()
    finally:
        temp_db.close()
