"""PostgreSQL-backed job scheduler with event-driven wakeup and recovery scans."""

import hashlib
import threading
import time
from typing import Optional

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.repository import DocumentRepository
from app.models.document import Document
from app.services.storage import (
    StorageConfigurationError,
    StorageConnectionError,
    StorageObjectNotFoundError,
    SupabaseStorageAdapter,
)
from worker.channel import BoundedJobChannel, ChannelClosedError

logger = get_logger("worker.scheduler")


class JobScheduler:
    """Dispatches due PostgreSQL jobs to the bounded channel on wakeups and recovery scans.

    Uses atomic PostgreSQL claiming (SELECT ... FOR UPDATE SKIP LOCKED) and bounds
    claims to available worker execution slots (accounting for buffered and active
    jobs in the BoundedJobChannel).
    """

    def __init__(
        self,
        repository: DocumentRepository,
        channel: BoundedJobChannel[Document],
        settings: Optional[Settings] = None,
        storage_adapter: Optional[SupabaseStorageAdapter] = None,
    ) -> None:
        self._repository = repository
        self._channel = channel
        self._settings = settings if settings is not None else get_settings()
        self._storage_adapter = storage_adapter
        self._last_upload_recovery_at: Optional[float] = None

    def _available_execution_slots(self) -> int:
        worker_headroom = max(
            0, self._settings.WORKER_CONCURRENCY - self._channel.outstanding_count()
        )
        return min(self._channel.available_capacity(), worker_headroom)

    def _next_recovery_wait_seconds(self, recovery_interval: float) -> float:
        if self._last_upload_recovery_at is None:
            return recovery_interval
        elapsed = time.monotonic() - self._last_upload_recovery_at
        return max(0.05, recovery_interval - elapsed)

    def _delete_stale_reservation(
        self,
        document_id: str,
        grace_period: float,
        reason: str,
    ) -> bool:
        """Conditionally remove a stale 'uploading' reservation and log outcome."""
        try:
            deleted = self._repository.delete_stale_uploading_document(
                document_id=document_id,
                grace_period_seconds=grace_period,
            )
        except Exception as exc:
            logger.error(
                "Failed to delete stale uploading reservation %s (%s): %s",
                document_id,
                reason,
                type(exc).__name__,
            )
            return False

        if deleted:
            logger.info(
                "Removed stale uploading reservation %s (%s)",
                document_id,
                reason,
            )
        return deleted

    def recover_stale_uploads(
        self,
        stop_event: Optional[threading.Event] = None,
    ) -> int:
        """Inspect and recover a bounded batch of stale 'uploading' reservations.

        Never holds a PostgreSQL transaction open while contacting Supabase Storage,
        never touches worker channel capacity accounting, and isolates Storage errors
        so normal queued job dispatch continues unaffected.
        """
        if self._storage_adapter is None:
            return 0

        grace_period = self._settings.UPLOAD_RECOVERY_GRACE_PERIOD_SECONDS
        batch_limit = self._settings.UPLOAD_RECOVERY_BATCH_SIZE

        try:
            stale_docs = self._repository.list_stale_uploading_documents(
                grace_period_seconds=grace_period,
                limit=batch_limit,
            )
        except Exception as exc:
            logger.error(
                "Failed to query stale uploading documents: %s",
                type(exc).__name__,
            )
            return 0

        if not stale_docs:
            return 0

        recovered_or_removed = 0
        for doc in stale_docs:
            if stop_event is not None and stop_event.is_set():
                break

            if not doc.storage_path:
                if self._delete_stale_reservation(doc.id, grace_period, "missing storage_path"):
                    recovered_or_removed += 1
                continue

            try:
                raw_bytes = self._storage_adapter.download_bytes(doc.storage_path)
            except StorageObjectNotFoundError:
                if self._delete_stale_reservation(doc.id, grace_period, "Storage object absent"):
                    recovered_or_removed += 1
                continue
            except (StorageConfigurationError, StorageConnectionError) as exc:
                logger.warning(
                    "Deferring stale upload recovery due to Storage unavailability "
                    "(document_id=%s, storage_path=%s): %s",
                    doc.id,
                    doc.storage_path,
                    type(exc).__name__,
                )
                break
            except Exception as exc:
                logger.error(
                    "Storage download failed during stale upload recovery "
                    "(document_id=%s, storage_path=%s): %s",
                    doc.id,
                    doc.storage_path,
                    type(exc).__name__,
                )
                continue

            actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha256 != doc.content_sha256:
                logger.error(
                    "Stale upload integrity verification failed: SHA-256 mismatch "
                    "(document_id=%s, storage_path=%s)",
                    doc.id,
                    doc.storage_path,
                )
                if self._delete_stale_reservation(doc.id, grace_period, "SHA-256 mismatch"):
                    recovered_or_removed += 1
                    try:
                        self._storage_adapter.delete_object(doc.storage_path)
                    except StorageObjectNotFoundError:
                        pass
                    except Exception as cleanup_exc:
                        logger.error(
                            "Orphaned Storage object left after deleting mismatched stale uploading "
                            "reservation (document_id=%s, storage_path=%s, operation=stale_integrity_cleanup): %s",
                            doc.id,
                            doc.storage_path,
                            type(cleanup_exc).__name__,
                        )
                continue

            try:
                recovered = self._repository.recover_stale_uploading_to_queued(
                    document_id=doc.id,
                    grace_period_seconds=grace_period,
                )
                if recovered is not None:
                    recovered_or_removed += 1
                    logger.info(
                        "Recovered stale uploading document %s to queued after SHA-256 verification",
                        doc.id,
                    )
            except Exception as exc:
                logger.error(
                    "Failed to promote verified stale uploading document %s to queued: %s",
                    doc.id,
                    type(exc).__name__,
                )

        return recovered_or_removed

    def poll_once(self) -> int:
        """Execute a single scheduler tick: expire exhausted leases, claim due jobs, dispatch.

        Returns:
            Number of claimed jobs dispatched into the channel.
        """
        expired_count = self._repository.fail_expired_exhausted_jobs(
            max_attempts=self._settings.WORKER_MAX_ATTEMPTS
        )
        if expired_count > 0:
            logger.warning(
                "Marked %d expired processing job(s) as failed after exhausting max attempts (%d)",
                expired_count,
                self._settings.WORKER_MAX_ATTEMPTS,
            )

        execution_headroom = max(
            0, self._settings.WORKER_CONCURRENCY - self._channel.outstanding_count()
        )
        reserved = self._channel.reserve(execution_headroom)
        if reserved <= 0:
            return 0

        dispatched = 0
        claimed_count = 0
        try:
            claimed_jobs = self._repository.claim_ingestion_jobs(
                limit=reserved,
                lease_duration_seconds=self._settings.WORKER_LEASE_DURATION_SECONDS,
                max_attempts=self._settings.WORKER_MAX_ATTEMPTS,
            )
            claimed_count = len(claimed_jobs)
            if not claimed_jobs:
                return 0

            for job in claimed_jobs:
                try:
                    accepted = self._channel.put_reserved(job)
                except ChannelClosedError:
                    accepted = False

                if accepted:
                    dispatched += 1
                else:
                    self._channel.release_reservation(1)
                    self._release_unbuffered_job(job)
        finally:
            unclaimed = max(0, reserved - claimed_count)
            if unclaimed > 0:
                self._channel.release_reservation(unclaimed)

        if dispatched > 0:
            logger.info(
                "Scheduler claimed and dispatched %d job(s) (buffered=%d, active=%d, outstanding=%d/%d)",
                dispatched,
                self._channel.size(),
                self._channel.active_count(),
                self._channel.outstanding_count(),
                min(self._channel.max_outstanding, self._settings.WORKER_CONCURRENCY),
            )
        return dispatched

    def _release_unbuffered_job(self, job: Document) -> None:
        if not job.claim_token:
            return
        try:
            self._repository.release_claimed_job(job.id, job.claim_token)
        except Exception as exc:
            logger.warning(
                "Failed to release unbuffered claim for document %s: %s",
                job.id,
                type(exc).__name__,
            )

    def run_forever(
        self,
        stop_event: threading.Event,
        wakeup_event: Optional[threading.Event] = None,
    ) -> None:
        """Run initial recovery scan, then wait for wakeup events or recovery interval."""
        recovery_interval = self._settings.WORKER_RECOVERY_INTERVAL_SECONDS
        wake = wakeup_event if wakeup_event is not None else threading.Event()

        logger.info(
            "Scheduler started (recovery_interval=%.2fs, workers=%d, channel_capacity=%d, lease_duration=%ds)",
            recovery_interval,
            self._settings.WORKER_CONCURRENCY,
            self._channel.capacity,
            self._settings.WORKER_LEASE_DURATION_SECONDS,
        )

        while not stop_event.is_set():
            wake.clear()
            if stop_event.is_set():
                break

            now_mono = time.monotonic()
            if (
                self._last_upload_recovery_at is None
                or (now_mono - self._last_upload_recovery_at) >= recovery_interval
            ):
                self._last_upload_recovery_at = now_mono
                self.recover_stale_uploads(stop_event=stop_event)

            if stop_event.is_set():
                break

            available_before = self._available_execution_slots()

            if available_before <= 0:
                wake.wait(timeout=self._next_recovery_wait_seconds(recovery_interval))
                continue

            try:
                dispatched = self.poll_once()
            except Exception as exc:
                logger.error("Scheduler poll failed: %s", type(exc).__name__)
                wake.wait(timeout=self._next_recovery_wait_seconds(recovery_interval))
                continue

            if stop_event.is_set():
                break

            if dispatched < available_before or self._available_execution_slots() == 0:
                wake.wait(timeout=self._next_recovery_wait_seconds(recovery_interval))

        logger.info("Scheduler stopped")
