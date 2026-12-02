"""PostgreSQL-backed job scheduler with event-driven wakeup and recovery scans."""

import threading
from typing import Optional

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.repository import DocumentRepository
from app.models.document import Document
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
    ) -> None:
        self._repository = repository
        self._channel = channel
        self._settings = settings if settings is not None else get_settings()

    def _available_execution_slots(self) -> int:
        worker_headroom = max(
            0, self._settings.WORKER_CONCURRENCY - self._channel.outstanding_count()
        )
        return min(self._channel.available_capacity(), worker_headroom)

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
            available_before = self._available_execution_slots()

            if available_before <= 0:
                wake.wait(timeout=recovery_interval)
                continue

            try:
                dispatched = self.poll_once()
            except Exception as exc:
                logger.error("Scheduler poll failed: %s", type(exc).__name__)
                wake.wait(timeout=recovery_interval)
                continue

            if stop_event.is_set():
                break

            if dispatched < available_before:
                # No additional due work was returned by PostgreSQL; wait for wakeup or recovery scan.
                wake.wait(timeout=recovery_interval)
            elif self._available_execution_slots() == 0:
                # Worker pool or channel is at capacity; wait until a job finishes or recovery interval elapses.
                wake.wait(timeout=recovery_interval)

        logger.info("Scheduler stopped")
