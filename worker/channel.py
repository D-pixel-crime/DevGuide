"""Bounded process-local in-memory channel for dispatching claimed jobs to workers."""

import threading
import time
from collections import deque
from typing import Generic, Optional, TypeVar

T = TypeVar("T")


class ChannelError(Exception):
    """Base error for BoundedJobChannel operations."""


class ChannelClosedError(ChannelError):
    """Raised when attempting to put to a closed channel or get from a closed, empty channel."""


class ChannelEmptyError(ChannelError):
    """Raised when a timed get() expires without an available item."""


class BoundedJobChannel(Generic[T]):
    """Thread-safe, fixed-capacity FIFO channel tracking all outstanding claimed jobs.

    Tracks:
    - reserved slots: pre-reserved before claiming from PostgreSQL
    - buffered items: jobs waiting in the in-memory queue
    - active items: jobs dequeued by workers that are still being processed

    Outstanding claimed jobs = reserved + buffered + active.
    A dequeued job continues consuming an outstanding slot until release(item) is called.
    This channel is strictly process-local and non-durable; PostgreSQL remains the
    source of truth for job state.
    """

    def __init__(self, capacity: int, max_outstanding: Optional[int] = None) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
        if max_outstanding is not None and (
            isinstance(max_outstanding, bool)
            or not isinstance(max_outstanding, int)
            or max_outstanding < 1
        ):
            raise ValueError(
                f"max_outstanding must be a positive integer, got {max_outstanding!r}"
            )
        self._capacity = capacity
        self._max_outstanding = (
            max_outstanding if max_outstanding is not None else capacity
        )
        self._queue: deque[T] = deque()
        self._active_items: dict[int, T] = {}
        self._reserved: int = 0
        self._closed = False
        self._cond = threading.Condition()

    @property
    def capacity(self) -> int:
        """Maximum number of items the channel can buffer."""
        return self._capacity

    @property
    def max_outstanding(self) -> int:
        """Maximum total outstanding jobs (reserved + buffered + active)."""
        return self._max_outstanding

    def size(self) -> int:
        """Return current number of buffered items waiting in the channel."""
        with self._cond:
            return len(self._queue)

    def active_count(self) -> int:
        """Return number of dequeued jobs currently in active processing."""
        with self._cond:
            return len(self._active_items)

    def outstanding_count(self) -> int:
        """Return total outstanding claimed jobs (reserved + buffered + active)."""
        with self._cond:
            return self._reserved + len(self._queue) + len(self._active_items)

    def _unlocked_available_capacity(self) -> int:
        if self._closed:
            return 0
        buffer_free = max(0, self._capacity - len(self._queue))
        outstanding = self._reserved + len(self._queue) + len(self._active_items)
        execution_free = max(0, self._max_outstanding - outstanding)
        return min(buffer_free, execution_free)

    def available_capacity(self) -> int:
        """Return number of additional jobs that can be claimed without exceeding limits."""
        with self._cond:
            return self._unlocked_available_capacity()

    def reserve(self, requested: int) -> int:
        """Atomically reserve up to requested slots before claiming jobs from PostgreSQL."""
        if requested <= 0:
            return 0
        with self._cond:
            avail = self._unlocked_available_capacity()
            granted = min(requested, avail)
            self._reserved += granted
            return granted

    def release_reservation(self, count: int = 1) -> int:
        """Release unused pre-claim reservations without leaking slots."""
        if count <= 0:
            return 0
        with self._cond:
            released = min(count, self._reserved)
            self._reserved -= released
            if released > 0:
                self._cond.notify_all()
            return released

    def put_reserved(self, item: T) -> bool:
        """Consume one pre-claim reservation to buffer a claimed job into the channel.

        Raises:
            ChannelClosedError: If the channel is already closed.
        """
        with self._cond:
            if self._closed:
                raise ChannelClosedError("Cannot enqueue into a closed channel")
            if self._reserved <= 0 or len(self._queue) >= self._capacity:
                return False
            self._reserved -= 1
            self._queue.append(item)
            self._cond.notify()
            return True

    def get(self, timeout: Optional[float] = None) -> T:
        """Remove and return the next item, moving its reservation to active processing.

        The item continues to consume an outstanding slot until release(item) is called.

        Raises:
            ChannelClosedError: If the channel is closed and empty.
            ChannelEmptyError: If timeout expires before an item becomes available.
        """
        with self._cond:
            deadline = None if timeout is None else (time.monotonic() + timeout)
            while not self._queue and not self._closed:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)
                else:
                    self._cond.wait()
            if self._queue:
                item = self._queue.popleft()
                self._active_items[id(item)] = item
                self._cond.notify()
                return item
            if self._closed:
                raise ChannelClosedError("Channel is closed and empty")
            raise ChannelEmptyError("Timed out waiting for job from channel")

    def release(self, item: T) -> bool:
        """Release an active job's outstanding slot after completion, failure, or abort.

        Idempotent: calling release() more than once for the same job instance is a no-op
        and returns False.
        """
        with self._cond:
            removed = self._active_items.pop(id(item), None)
            if removed is None:
                return False
            self._cond.notify_all()
            return True

    def drain(self) -> list[T]:
        """Remove and return all currently buffered items."""
        with self._cond:
            items = list(self._queue)
            self._queue.clear()
            self._cond.notify_all()
            return items

    def close(self) -> None:
        """Close the channel and wake all waiting producers and consumers."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
