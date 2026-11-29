"""Health and readiness probe endpoints."""

from collections.abc import Callable
from typing import Any, Optional

from fastapi import APIRouter, Request, Response, status

from app.core.config import Settings, get_settings
from app.db.postgres import PostgresDatabase, check_postgres_readiness

router = APIRouter(tags=["Health & Readiness"])

EVALUATED_COMPONENTS = ("postgres",)


def get_default_readiness_checks(
    settings: Optional[Settings] = None,
    db: Optional[PostgresDatabase] = None,
) -> dict[str, Callable[[], Any]]:
    """Return the default readiness check callables for PostgreSQL."""
    if db is not None:
        return {"postgres": db.check_readiness}
    target_settings = settings if settings is not None else get_settings()
    return {
        "postgres": lambda: check_postgres_readiness(
            db_url=target_settings.SUPABASE_DB_URL,
            max_size=target_settings.DB_POOL_MAX_SIZE,
        ),
    }


@router.get("/healthz", summary="Liveness probe")
def healthz() -> dict[str, str]:
    """Process liveness probe confirming the application process is running.

    This check is completely decoupled from PostgreSQL, Gemini,
    or any external services.
    """
    return {"status": "ok"}


@router.get("/readyz", summary="Readiness probe")
def readyz(request: Request, response: Response) -> dict[str, Any]:
    """Readiness probe verifying PostgreSQL connectivity with SELECT 1.

    Gemini is never checked and a missing or empty GEMINI_API_KEY does not
    affect readiness.

    Returns HTTP 200 with status 'ready' when PostgreSQL check succeeds.
    Returns HTTP 503 with status 'not_ready' if the check fails or is uninitialized.
    """
    checks_map: dict[str, Callable[[], Any]] | None = getattr(
        request.app.state, "readiness_checks", None
    )
    if checks_map is None:
        app_settings = getattr(request.app.state, "settings", None)
        app_db = getattr(request.app.state, "db", None)
        checks_map = get_default_readiness_checks(app_settings, db=app_db)

    results: dict[str, str] = {}
    all_ready = True

    for component in EVALUATED_COMPONENTS:
        check_fn = checks_map.get(component)
        if check_fn is None:
            val = "not_initialized"
        else:
            try:
                check_result = check_fn()
                if check_result is True or check_result == "ok":
                    val = "ok"
                elif check_result == "not_initialized":
                    val = "not_initialized"
                else:
                    val = "error"
            except Exception:
                val = "error"

        results[component] = val
        if val != "ok":
            all_ready = False

    if all_ready:
        return {
            "status": "ready",
            "checks": results,
        }

    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "not_ready",
        "checks": results,
    }
