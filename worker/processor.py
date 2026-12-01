"""Worker job processor executing download, verification, extraction, chunking, embedding, and atomic commit."""

import hashlib
import threading
from typing import Optional

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.repository import DocumentRepository, StaleClaimError
from app.models.document import Document
from app.services.embedding import GeminiEmbeddingAdapter
from app.services.ingestion import build_chunk_records_for_upload, validate_upload
from app.services.storage import SupabaseStorageAdapter
from worker.errors import (
    DocumentIntegrityError,
    classify_failure,
    compute_retry_delay_seconds,
)

logger = get_logger("worker.processor")


class _LeaseRenewer:
    """Background heartbeat thread renewing a claimed document's PostgreSQL lease."""

    def __init__(
        self,
        repository: DocumentRepository,
        document_id: str,
        claim_token: str,
        lease_duration_seconds: int,
        renewal_interval_seconds: float,
    ) -> None:
        self._repository = repository
        self._document_id = document_id
        self._claim_token = claim_token
        self._lease_duration_seconds = lease_duration_seconds
        self._renewal_interval_seconds = renewal_interval_seconds
        self._stop_event = threading.Event()
        self.lease_lost = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"lease-renewer-{document_id[:8]}",
            daemon=False,
        )

    def start(self) -> None:
        """Start periodic lease renewal."""
        self._thread.start()

    def is_alive(self) -> bool:
        """Return True if the lease-renewal thread is currently alive."""
        return self._thread.is_alive()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal renewal thread to stop and wait until it exits completely."""
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(
                    "Lease renewal thread for document %s still running after %.1fs; waiting for exit",
                    self._document_id,
                    timeout,
                )
                self._thread.join()

    def _run(self) -> None:
        while not self._stop_event.wait(timeout=self._renewal_interval_seconds):
            try:
                renewed = self._repository.renew_document_lease(
                    document_id=self._document_id,
                    claim_token=self._claim_token,
                    lease_duration_seconds=self._lease_duration_seconds,
                )
            except Exception as exc:
                logger.warning(
                    "Lease renewal attempt failed for document %s: %s",
                    self._document_id,
                    type(exc).__name__,
                )
                continue

            if not renewed:
                logger.warning(
                    "Lost lease ownership for document %s (deleted or reclaimed)",
                    self._document_id,
                )
                self.lease_lost.set()
                self._stop_event.set()
                break


class DocumentJobProcessor:
    """Processes claimed document ingestion jobs using shared application services."""

    def __init__(
        self,
        repository: DocumentRepository,
        storage_adapter: SupabaseStorageAdapter,
        embedding_adapter: GeminiEmbeddingAdapter,
        settings: Optional[Settings] = None,
    ) -> None:
        self._repository = repository
        self._storage_adapter = storage_adapter
        self._embedding_adapter = embedding_adapter
        self._settings = settings if settings is not None else get_settings()
        self._renewers_lock = threading.Lock()
        self._active_renewers: set[_LeaseRenewer] = set()

    def active_lease_renewer_count(self) -> int:
        """Return number of lease-renewal threads currently alive."""
        with self._renewers_lock:
            return sum(1 for r in self._active_renewers if r.is_alive())

    def wait_for_active_renewers(self) -> None:
        """Wait until all registered lease-renewal threads have exited."""
        while True:
            with self._renewers_lock:
                snapshot = list(self._active_renewers)
            alive = [r for r in snapshot if r.is_alive()]
            if not alive:
                return
            for renewer in alive:
                renewer.stop()

    def process_job(self, job: Document) -> Optional[Document]:
        """Process a single claimed document job end-to-end with lease renewal and fencing.

        Returns the updated Document on ready/retry/failed transitions, or None if the
        claim was lost or the document was deleted concurrently.
        """
        if not job.claim_token:
            raise ValueError(f"Claimed job for document '{job.id}' is missing claim_token")

        claim_token = job.claim_token
        renewer = _LeaseRenewer(
            repository=self._repository,
            document_id=job.id,
            claim_token=claim_token,
            lease_duration_seconds=self._settings.WORKER_LEASE_DURATION_SECONDS,
            renewal_interval_seconds=self._settings.effective_lease_renewal_interval_seconds,
        )
        with self._renewers_lock:
            self._active_renewers.add(renewer)
        renewer.start()

        try:
            if not job.storage_path:
                raise DocumentIntegrityError("Document record is missing storage_path")

            raw_bytes = self._storage_adapter.download_bytes(job.storage_path)

            actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha256 != job.content_sha256:
                raise DocumentIntegrityError(
                    "Downloaded Storage bytes failed SHA-256 integrity verification"
                )

            if renewer.lease_lost.is_set():
                raise StaleClaimError("Lease lost before extraction")

            upload = validate_upload(
                filename=job.filename,
                content=raw_bytes,
                max_upload_mb=self._settings.MAX_UPLOAD_MB,
            )
            if upload.file_type != job.file_type:
                raise DocumentIntegrityError(
                    f"Validated file_type '{upload.file_type}' does not match stored '{job.file_type}'"
                )

            if renewer.lease_lost.is_set():
                raise StaleClaimError("Lease lost before embedding")

            chunk_records = build_chunk_records_for_upload(
                upload=upload,
                document_id=job.id,
                embedding_adapter=self._embedding_adapter,
                chunk_size=self._settings.CHUNK_SIZE,
                chunk_overlap=self._settings.CHUNK_OVERLAP,
            )

            if renewer.lease_lost.is_set():
                raise StaleClaimError("Lease lost before atomic persistence")

            updated = self._repository.complete_document_ingestion(
                document_id=job.id,
                claim_token=claim_token,
                chunks=chunk_records,
            )
            logger.info(
                "Completed ingestion for document %s (chunks=%d, attempt=%d)",
                updated.id,
                updated.chunk_count,
                updated.attempt_count,
            )
            return updated

        except StaleClaimError as exc:
            logger.warning(
                "Discarding stale ingestion result for document %s: %s",
                job.id,
                exc,
            )
            return None

        except Exception as exc:
            if renewer.lease_lost.is_set():
                logger.warning(
                    "Discarding failure update for document %s because lease was already lost",
                    job.id,
                )
                return None

            classification = classify_failure(exc)
            retry_delay: Optional[float] = None
            if (
                classification.is_transient
                and job.attempt_count < self._settings.WORKER_MAX_ATTEMPTS
            ):
                retry_delay = compute_retry_delay_seconds(
                    attempt_count=job.attempt_count,
                    base_delay_seconds=self._settings.WORKER_RETRY_BASE_DELAY_SECONDS,
                    max_delay_seconds=self._settings.WORKER_RETRY_MAX_DELAY_SECONDS,
                )

            try:
                updated = self._repository.record_document_failure(
                    document_id=job.id,
                    claim_token=claim_token,
                    failure_reason=classification.reason,
                    retry_delay_seconds=retry_delay,
                )
            except Exception as record_exc:
                logger.error(
                    "Failed to record failure state for document %s: %s",
                    job.id,
                    type(record_exc).__name__,
                )
                return None

            if updated is None:
                logger.warning(
                    "Skipped failure update for document %s (deleted or claim_token superseded)",
                    job.id,
                )
                return None

            if updated.ingestion_status == "queued":
                logger.warning(
                    "Transient failure for document %s (attempt=%d/%d); scheduled retry in %.1fs: %s",
                    updated.id,
                    updated.attempt_count,
                    self._settings.WORKER_MAX_ATTEMPTS,
                    retry_delay or 0.0,
                    classification.reason,
                )
            else:
                logger.error(
                    "Document %s marked failed (attempt=%d, transient=%s): %s",
                    updated.id,
                    updated.attempt_count,
                    classification.is_transient,
                    classification.reason,
                )
            return updated

        finally:
            try:
                renewer.stop()
            finally:
                with self._renewers_lock:
                    self._active_renewers.discard(renewer)
