"""DevGuide main application entry point and factory."""

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import api_router
from app.api.routes_health import router as health_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.db.postgres import PostgresDatabase
from worker.runtime import WorkerRuntime

logger = get_logger("app.main")


@asynccontextmanager
async def default_lifespan(app_instance: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context manager for the shared PostgreSQL pool and worker runtime."""
    db: Optional[PostgresDatabase] = getattr(app_instance.state, "db", None)
    worker_runtime: Optional[WorkerRuntime] = getattr(
        app_instance.state, "worker_runtime", None
    )
    try:
        if db is not None and db.is_configured:
            try:
                db.open()
            except Exception as exc:
                logger.error(
                    "Failed to initialize PostgreSQL connection pool during startup: %s",
                    type(exc).__name__,
                )

            if worker_runtime is not None:
                worker_runtime.start()

        yield
    finally:
        if worker_runtime is not None:
            worker_runtime.stop()
        if db is not None:
            db.close()


def create_app(
    settings: Optional[Settings] = None,
    readiness_checks: Optional[dict[str, Callable[[], Any]]] = None,
    lifespan_handler: Optional[Any] = None,
    db: Optional[PostgresDatabase] = None,
    worker_runtime: Optional[WorkerRuntime] = None,
) -> FastAPI:
    """Application factory for DevGuide.

    Creates and configures a FastAPI instance with standard metadata,
    routes, logging, exception handlers, and injectable dependencies.
    Does not open PostgreSQL or Gemini connections at import time.
    """
    resolved_settings = settings if settings is not None else get_settings()

    configure_logging()

    effective_lifespan = (
        lifespan_handler if lifespan_handler is not None else default_lifespan
    )

    app = FastAPI(
        title="DevGuide",
        description="Local developer documentation assistant.",
        version="0.1.0",
        lifespan=effective_lifespan,
    )

    # Store resolved settings, shared database pool manager, and worker runtime in app state
    app.state.settings = resolved_settings
    pool_max_size = max(
        resolved_settings.DB_POOL_MAX_SIZE,
        resolved_settings.WORKER_CONCURRENCY * 2 + 4,
    )
    resolved_db = (
        db
        if db is not None
        else PostgresDatabase(
            db_url=resolved_settings.SUPABASE_DB_URL,
            max_size=pool_max_size,
            settings=resolved_settings,
        )
    )
    app.state.db = resolved_db
    app.state.worker_runtime = (
        worker_runtime
        if worker_runtime is not None
        else WorkerRuntime(
            settings=resolved_settings,
            db=resolved_db,
        )
    )

    def postgres_readiness_wrapper() -> str:
        return resolved_db.check_readiness()

    app.state.readiness_checks = (
        readiness_checks
        if readiness_checks is not None
        else {"postgres": postgres_readiness_wrapper}
    )

    # Register routers
    app.include_router(health_router)
    app.include_router(api_router)

    # Global generic exception handler for unexpected application errors
    @app.exception_handler(Exception)
    def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Handle unexpected errors without leaking internals or swallowing HTTPExceptions."""
        if isinstance(exc, StarletteHTTPException):
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
                headers=getattr(exc, "headers", None),
            )

        logger.error(
            "Unexpected error during request processing: %s",
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    return app


# Export module-level app instance for Uvicorn
app = create_app()

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=True,
    )
