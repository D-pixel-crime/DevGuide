"""REST API routes for document upload, listing, detail, and deletion."""

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.postgres import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseStorageError,
    PostgresDatabase,
)
from app.db.repository import (
    DocumentNotFoundError,
    DocumentRepository,
    DocumentStateConflictError,
    DuplicateDocumentError,
)
from app.models.schemas import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentResponse,
    ErrorResponse,
)
from app.services.ingestion import (
    FileSizeLimitExceededError,
    FileValidationError,
    IngestionService,
    TextExtractionError,
)
from app.services.storage import (
    StorageConfigurationError,
    StorageConnectionError,
    StorageError,
    SupabaseStorageAdapter,
)

logger = get_logger("app.api.routes_documents")

router = APIRouter(tags=["documents"])

CHUNK_READ_SIZE = 64 * 1024  # 64 KB read buffer for streaming size enforcement


def get_app_settings(request: Request) -> Settings:
    """Retrieve application-scoped Settings from app state with fallback to get_settings()."""
    app_settings = getattr(request.app.state, "settings", None)
    if app_settings is not None and isinstance(app_settings, Settings):
        return app_settings
    return get_settings()


def get_app_db(request: Request) -> PostgresDatabase:
    """Retrieve application-scoped PostgresDatabase pool manager from app state."""
    app_db = getattr(request.app.state, "db", None)
    if app_db is not None and isinstance(app_db, PostgresDatabase):
        return app_db
    settings = get_app_settings(request)
    db = PostgresDatabase(
        db_url=settings.SUPABASE_DB_URL,
        max_size=settings.DB_POOL_MAX_SIZE,
        settings=settings,
    )
    request.app.state.db = db
    return db


def read_upload_file_bytes(upload_file: UploadFile, max_bytes: int) -> bytes:
    """Read bytes from UploadFile enforcing max_bytes limit while streaming."""
    limit_mb = max_bytes // (1024 * 1024)

    if upload_file.size is not None and upload_file.size > max_bytes:
        raise FileSizeLimitExceededError(
            f"File size exceeds maximum allowed upload limit of {limit_mb} MB ({max_bytes} bytes)"
        )

    chunks: list[bytes] = []
    total_bytes = 0

    while True:
        chunk = upload_file.file.read(CHUNK_READ_SIZE)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise FileSizeLimitExceededError(
                f"File size exceeds maximum allowed upload limit of {limit_mb} MB ({max_bytes} bytes)"
            )
        chunks.append(chunk)

    return b"".join(chunks)


def get_ingestion_service(
    settings: Settings = Depends(get_app_settings),
    db: PostgresDatabase = Depends(get_app_db),
) -> IngestionService:
    """Dependency provider for IngestionService using application-scoped pool and settings."""
    repository = DocumentRepository(db=db, settings=settings)
    storage_adapter = SupabaseStorageAdapter(settings=settings)
    return IngestionService(
        repository=repository,
        storage_adapter=storage_adapter,
        settings=settings,
    )


def _wake_worker_runtime(request: Request) -> None:
    """Best-effort wakeup of the in-process worker scheduler after a committed enqueue."""
    runtime = getattr(request.app.state, "worker_runtime", None)
    if runtime is None:
        return
    wake_fn = getattr(runtime, "wake", None)
    if not callable(wake_fn):
        return
    try:
        wake_fn()
    except Exception as exc:
        logger.warning(
            "Failed to wake worker runtime after document enqueue: %s",
            type(exc).__name__,
        )


@router.post(
    "/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and queue a document for asynchronous indexing",
    responses={
        400: {"model": ErrorResponse, "description": "Unsupported file type, corrupt file, or invalid content"},
        409: {"model": ErrorResponse, "description": "Duplicate document content SHA-256 hash or upload state conflict"},
        413: {"model": ErrorResponse, "description": "Uploaded file exceeds maximum allowed upload limit"},
        500: {"model": ErrorResponse, "description": "Database or Storage failure while queueing document"},
        503: {"model": ErrorResponse, "description": "PostgreSQL database or Supabase Storage unavailable"},
    },
)
def upload_document(
    request: Request,
    file: UploadFile = File(...),
    service: IngestionService = Depends(get_ingestion_service),
    settings: Settings = Depends(get_app_settings),
) -> DocumentResponse:
    """Validate, store original bytes, and enqueue a document (.pdf, .md, or .txt) for async indexing."""
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    try:
        content = read_upload_file_bytes(file, max_bytes=max_bytes)
        filename = file.filename or ""
        document = service.enqueue_document(filename=filename, content=content)
        _wake_worker_runtime(request)
        return DocumentResponse.model_validate(document)
    except FileSizeLimitExceededError as exc:
        raise HTTPException(
            status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
            detail=str(exc),
        ) from exc
    except (DuplicateDocumentError, DocumentStateConflictError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (FileValidationError, TextExtractionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (DatabaseConfigurationError, DatabaseConnectionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL database is unavailable",
        ) from exc
    except StorageConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase Storage is not configured",
        ) from exc
    except StorageConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase Storage is unavailable",
        ) from exc
    except (
        DatabaseStorageError,
        StorageError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Storage or database failure while queueing document",
        ) from exc


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List all indexed documents",
    responses={
        500: {"model": ErrorResponse, "description": "Internal storage failure during document listing"},
        503: {"model": ErrorResponse, "description": "PostgreSQL database unavailable"},
    },
)
def list_documents(
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentListResponse:
    """List all indexed documents and their summary metadata."""
    try:
        docs = service.list_documents()
    except (DatabaseConfigurationError, DatabaseConnectionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL database is unavailable",
        ) from exc
    except DatabaseStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database storage failure during document listing",
        ) from exc
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(d) for d in docs],
        total=len(docs),
    )


@router.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve document metadata by ID",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid document UUID format"},
        404: {"model": ErrorResponse, "description": "Document not found"},
        500: {"model": ErrorResponse, "description": "Internal storage failure during document retrieval"},
        503: {"model": ErrorResponse, "description": "PostgreSQL database unavailable"},
    },
)
def get_document(
    document_id: str,
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentResponse:
    """Retrieve metadata for a single document by its UUID."""
    try:
        doc = service.get_document(document_id)
        return DocumentResponse.model_validate(doc)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (DatabaseConfigurationError, DatabaseConnectionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL database is unavailable",
        ) from exc
    except DatabaseStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database storage failure during document retrieval",
        ) from exc


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete document and its indexed chunks",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid document UUID format"},
        404: {"model": ErrorResponse, "description": "Document not found"},
        500: {"model": ErrorResponse, "description": "Database storage failure during deletion"},
        503: {"model": ErrorResponse, "description": "PostgreSQL database unavailable"},
    },
)
def delete_document(
    document_id: str,
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentDeleteResponse:
    """Delete a document and its cascaded chunks in a single PostgreSQL transaction."""
    try:
        result = service.delete_document(document_id)
        return DocumentDeleteResponse(
            id=result.id,
            deleted=result.deleted,
            chunks_removed=result.chunks_removed,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (DatabaseConfigurationError, DatabaseConnectionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL database is unavailable",
        ) from exc
    except DatabaseStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database storage failure during document deletion",
        ) from exc
    except StorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document metadata was deleted from PostgreSQL, but deleting the stored file from Supabase Storage failed",
        ) from exc


@router.post(
    "/documents/{document_id}/retry",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Manually retry a failed document ingestion job",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid document UUID format"},
        404: {"model": ErrorResponse, "description": "Document not found"},
        409: {"model": ErrorResponse, "description": "Document is not in failed state"},
        500: {"model": ErrorResponse, "description": "Database storage failure during retry"},
        503: {"model": ErrorResponse, "description": "PostgreSQL database unavailable"},
    },
)
def retry_document(
    document_id: str,
    request: Request,
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentResponse:
    """Re-queue a failed document so the ingestion worker retries processing."""
    try:
        document = service.retry_document(document_id)
        _wake_worker_runtime(request)
        return DocumentResponse.model_validate(document)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found",
        ) from exc
    except DocumentStateConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (DatabaseConfigurationError, DatabaseConnectionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL database is unavailable",
        ) from exc
    except DatabaseStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database storage failure during document retry",
        ) from exc
