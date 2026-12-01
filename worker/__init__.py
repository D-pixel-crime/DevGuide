"""Asynchronous document ingestion worker package for DevGuide."""

from worker.channel import BoundedJobChannel, ChannelClosedError, ChannelEmptyError
from worker.errors import (
    DocumentIntegrityError,
    FailureClassification,
    classify_failure,
    compute_retry_delay_seconds,
    sanitize_failure_reason,
)
from worker.processor import DocumentJobProcessor
from worker.runtime import WorkerRuntime
from worker.scheduler import JobScheduler

__all__ = [
    "BoundedJobChannel",
    "ChannelClosedError",
    "ChannelEmptyError",
    "DocumentIntegrityError",
    "DocumentJobProcessor",
    "FailureClassification",
    "JobScheduler",
    "WorkerRuntime",
    "classify_failure",
    "compute_retry_delay_seconds",
    "sanitize_failure_reason",
]
