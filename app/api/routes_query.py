"""REST API route handler for end-to-end question answering (POST /api/v1/query)."""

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
from app.models.schemas import ErrorResponse, QueryRequest, QueryResponse
from app.services.embedding import (
    EmbeddingAuthenticationError,
    EmbeddingError,
    EmbeddingProviderError,
    GeminiEmbeddingAdapter,
)
from app.services.generation import (
    AnswerContextBuilder,
    GeminiGenerationAdapter,
    GenerationAuthenticationError,
    GenerationError,
    GenerationProviderError,
    InvalidGenerationResponseError,
)
from app.services.query import QueryService
from app.services.retrieval import InvalidQueryError, RetrievalService

logger = get_logger("app.api.routes_query")

router = APIRouter(tags=["query"])


def get_query_service(
    settings: Settings = Depends(get_app_settings),
    db: PostgresDatabase = Depends(get_app_db),
) -> QueryService:
    """Dependency provider for QueryService using application-scoped pool and settings."""
    repository = DocumentRepository(db=db, settings=settings)
    embedding_adapter = GeminiEmbeddingAdapter(settings=settings)
    retrieval_service = RetrievalService(
        repository=repository,
        embedding_adapter=embedding_adapter,
        settings=settings,
    )
    generation_adapter = GeminiGenerationAdapter(settings=settings)
    context_builder = AnswerContextBuilder(settings=settings)
    return QueryService(
        retrieval_service=retrieval_service,
        generation_adapter=generation_adapter,
        context_builder=context_builder,
        settings=settings,
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a natural language question with evidence-grounded answer",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid question string or top_k out of bounds"},
        500: {"model": ErrorResponse, "description": "Storage or generation service failure during query"},
        503: {"model": ErrorResponse, "description": "PostgreSQL database or upstream Gemini API unavailable"},
    },
)
def query(
    request: QueryRequest,
    service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    """Ask a natural language question against the knowledge base."""
    try:
        result = service.query(
            question=request.question,
            top_k=request.top_k,
        )
        return QueryResponse.model_validate(result)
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
    except (
        EmbeddingAuthenticationError,
        GenerationAuthenticationError,
        EmbeddingProviderError,
        GenerationProviderError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except InvalidGenerationResponseError as exc:
        logger.error("Malformed or empty generation response: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Generation service returned an invalid or empty response",
        ) from exc
    except (EmbeddingError, GenerationError, DatabaseStorageError, ChunkValidationError) as exc:
        logger.error("Internal service failure during query processing: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Storage or generation service failure during query",
        ) from exc
