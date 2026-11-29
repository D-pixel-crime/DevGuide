"""REST API route handler for semantic retrieval without generation (POST /api/v1/retrieve)."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.routes_documents import get_app_db, get_app_settings
from app.core.config import Settings
from app.core.logging import get_logger
from app.db.postgres import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseStorageError,
    PostgresDatabase,
)
from app.db.repository import DocumentRepository
from app.models.chunk import ChunkValidationError
from app.models.schemas import ErrorResponse, RetrieveRequest, RetrieveResponse
from app.services.embedding import (
    EmbeddingAuthenticationError,
    EmbeddingError,
    EmbeddingProviderError,
    GeminiEmbeddingAdapter,
)
from app.services.retrieval import InvalidQueryError, RetrievalService

logger = get_logger("app.api.routes_retrieve")

router = APIRouter(tags=["retrieval"])


def get_retrieval_service(
    settings: Settings = Depends(get_app_settings),
    db: PostgresDatabase = Depends(get_app_db),
) -> RetrievalService:
    """Dependency provider for RetrievalService using application-scoped pool and settings."""
    repository = DocumentRepository(db=db, settings=settings)
    embedding_adapter = GeminiEmbeddingAdapter(settings=settings)
    return RetrievalService(
        repository=repository,
        embedding_adapter=embedding_adapter,
        settings=settings,
    )


@router.post(
    "/retrieve",
    response_model=RetrieveResponse,
    status_code=status.HTTP_200_OK,
    summary="Semantic retrieval of relevant chunks without generation",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid question string or top_k out of bounds"},
        500: {"model": ErrorResponse, "description": "PostgreSQL or embedding failure during retrieval"},
        503: {"model": ErrorResponse, "description": "PostgreSQL database or upstream Gemini API unavailable"},
    },
)
def retrieve(
    request: RetrieveRequest,
    service: RetrievalService = Depends(get_retrieval_service),
) -> RetrieveResponse:
    """Search for relevant document chunks using pgvector cosine distance without calling generation."""
    try:
        result = service.retrieve(
            question=request.question,
            top_k=request.top_k,
        )
        return RetrieveResponse.model_validate(result)
    except InvalidQueryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (DatabaseConfigurationError, DatabaseConnectionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL database is unavailable",
        ) from exc
    except (EmbeddingProviderError, EmbeddingAuthenticationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, DatabaseStorageError, ChunkValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Storage or embedding service failure during retrieval",
        ) from exc
