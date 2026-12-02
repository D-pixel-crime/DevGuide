"""In-process ingestion worker runtime sharing the FastAPI PostgreSQL pool."""

import threading
import time
from typing import Optional

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.postgres import PostgresDatabase
from app.db.repository import DocumentRepository
from app.models.document import Document
from app.services.embedding import GeminiEmbeddingAdapter
from app.services.storage import SupabaseStorageAdapter
from worker.channel import BoundedJobChannel, ChannelClosedError, ChannelEmptyError
from worker.processor import DocumentJobProcessor
from worker.scheduler import JobScheduler

logger = get_logger("worker.runtime")


class WorkerRuntime:
    """Manages the in-process worker lifecycle: scheduler, channel, and bounded worker pool.

    Uses a shared PostgresDatabase instance whose open/close lifecycle is owned by FastAPI.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        db: Optional[PostgresDatabase] = None,
        repository: Optional[DocumentRepository] = None,
        storage_adapter: Optional[SupabaseStorageAdapter] = None,
        embedding_adapter: Optional[GeminiEmbeddingAdapter] = None,
    ) -> None:
        self._settings = settings if settings is not None else get_settings()
        if db is not None:
            self._db = db
        elif repository is not None:
            self._db = repository.db
        else:
            raise ValueError(
                "WorkerRuntime requires a shared PostgresDatabase instance via 'db' or 'repository'"
            )
        self._repository = (
            repository
            if repository is not None
            else DocumentRepository(db=self._db, settings=self._settings)
        )
        self._storage_adapter = (
            storage_adapter
            if storage_adapter is not None
            else SupabaseStorageAdapter(settings=self._settings)
        )
        self._embedding_adapter = (
            embedding_adapter
            if embedding_adapter is not None
            else GeminiEmbeddingAdapter(settings=self._settings)
        )
        self._channel: BoundedJobChannel[Document] = BoundedJobChannel(
            capacity=self._settings.WORKER_CHANNEL_CAPACITY,
            max_outstanding=self._settings.WORKER_CONCURRENCY,
        )
        self._scheduler = JobScheduler(
            repository=self._repository,
            channel=self._channel,
            settings=self._settings,
            storage_adapter=self._storage_adapter,
        )
        self._processor = DocumentJobProcessor(
            repository=self._repository,
            storage_adapter=self._storage_adapter,
            embedding_adapter=self._embedding_adapter,
            settings=self._settings,
        )
        self._stop_event = threading.Event()
        self._wakeup_event = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._scheduler_thread: Optional[threading.Thread] = None
        self._worker_threads: list[threading.Thread] = []
        self._started = False
        self._stopped = False

    @property
    def channel(self) -> BoundedJobChannel[Document]:
        """Process-local bounded dispatch channel."""
        return self._channel

    @property
    def scheduler(self) -> JobScheduler:
        """PostgreSQL-backed job scheduler."""
        return self._scheduler

    @property
    def processor(self) -> DocumentJobProcessor:
        """Document ingestion job processor."""
        return self._processor

    @property
    def db(self) -> PostgresDatabase:
        """Shared PostgreSQL pool manager (lifecycle owned by FastAPI)."""
        return self._db

    def start(self) -> None:
        """Start the bounded worker pool and scheduler threads using the shared pool."""
        with self._lifecycle_lock:
            if self._started or self._stopped:
                return

            self._worker_threads = []
            for idx in range(self._settings.WORKER_CONCURRENCY):
                thread = threading.Thread(
                    target=self._worker_loop,
                    args=(idx,),
                    name=f"devguide-worker-{idx}",
                    daemon=False,
                )
                thread.start()
                self._worker_threads.append(thread)

            self._scheduler_thread = threading.Thread(
                target=self._scheduler.run_forever,
                args=(self._stop_event, self._wakeup_event),
                name="devguide-scheduler",
                daemon=False,
            )
            self._scheduler_thread.start()
            self._started = True

        logger.info(
            "Worker runtime started (workers=%d, channel_capacity=%d)",
            self._settings.WORKER_CONCURRENCY,
            self._settings.WORKER_CHANNEL_CAPACITY,
        )

    def wake(self) -> bool:
        """Signal the scheduler to wake immediately if the runtime is running."""
        if not self._started or self._stopped or self._stop_event.is_set():
            return False
        self._wakeup_event.set()
        return True

    def request_stop(self) -> None:
        """Signal scheduler and workers to begin graceful shutdown."""
        self._stop_event.set()
        self._wakeup_event.set()
        self._channel.close()

    def _alive_thread_names(self) -> list[str]:
        names: list[str] = []
        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            names.append(self._scheduler_thread.name)
        for thread in self._worker_threads:
            if thread.is_alive():
                names.append(thread.name)
        return names

    def stop(self, timeout: Optional[float] = None) -> bool:
        """Stop claiming jobs, release buffered jobs, and wait for all threads to exit.

        Does not close the shared PostgreSQL pool; the owning FastAPI lifespan must
        close the pool only after stop() returns.

        Returns:
            True if all threads exited within shutdown_timeout, False if shutdown
            timeout was exceeded and the runtime waited for remaining threads before
            returning.
        """
        with self._lifecycle_lock:
            if self._stopped:
                return True
            self._stopped = True
            was_started = self._started

        self.request_stop()
        if (
            not was_started
            and not self._alive_thread_names()
            and self._processor.active_lease_renewer_count() == 0
        ):
            return True

        shutdown_timeout = (
            timeout if timeout is not None else self._settings.WORKER_SHUTDOWN_TIMEOUT_SECONDS
        )
        logger.info("Stopping worker runtime (timeout=%.1fs)...", shutdown_timeout)

        deadline = time.monotonic() + shutdown_timeout

        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            remaining = max(0.0, deadline - time.monotonic())
            self._scheduler_thread.join(timeout=remaining)

        # Release any unstarted jobs left in the process-local channel back to queued
        self._drain_and_release_buffered()

        for thread in self._worker_threads:
            if thread.is_alive():
                remaining = max(0.0, deadline - time.monotonic())
                thread.join(timeout=remaining)

        alive_threads = self._alive_thread_names()
        active_renewers = self._processor.active_lease_renewer_count()
        timed_out = bool(alive_threads or active_renewers > 0)

        if timed_out:
            logger.warning(
                "Shutdown timeout (%.1fs) reached while threads remain active "
                "(threads=%s, active_lease_renewers=%d); waiting for all in-flight work "
                "before returning",
                shutdown_timeout,
                alive_threads,
                active_renewers,
            )
            if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
                self._scheduler_thread.join()
            for thread in self._worker_threads:
                if thread.is_alive():
                    thread.join()
            self._processor.wait_for_active_renewers()
            self._drain_and_release_buffered()
            logger.warning(
                "All in-flight worker and lease-renewal threads exited after shutdown timeout"
            )
            return False

        self._processor.wait_for_active_renewers()
        logger.info("Worker runtime stopped cleanly")
        return True

    def _drain_and_release_buffered(self) -> None:
        for buffered_job in self._channel.drain():
            self._best_effort_release_job(buffered_job)

    def _best_effort_release_job(self, job: Document) -> None:
        if not job.claim_token:
            return
        try:
            self._repository.release_claimed_job(job.id, job.claim_token)
        except Exception as exc:
            logger.warning(
                "Failed to release buffered job %s during shutdown: %s",
                job.id,
                type(exc).__name__,
            )

    def _worker_loop(self, worker_index: int) -> None:
        logger.info("Worker-%d ready", worker_index)
        while not self._stop_event.is_set():
            try:
                job = self._channel.get(timeout=0.5)
            except ChannelEmptyError:
                continue
            except ChannelClosedError:
                break

            if self._stop_event.is_set():
                try:
                    self._best_effort_release_job(job)
                finally:
                    self._channel.release(job)
                    self._wakeup_event.set()
                break

            try:
                self._processor.process_job(job)
            except Exception as exc:
                logger.error(
                    "Unhandled error in worker-%d processing document %s: %s",
                    worker_index,
                    job.id,
                    type(exc).__name__,
                )
            finally:
                self._channel.release(job)
                self._wakeup_event.set()

        logger.info("Worker-%d exited", worker_index)
