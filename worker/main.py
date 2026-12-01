"""Entry point for the standalone DevGuide asynchronous document ingestion worker."""

import signal
import sys
from typing import Any

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from worker.runtime import WorkerRuntime

logger = get_logger("worker.main")


def main() -> int:
    """Run the standalone DevGuide ingestion worker process until interrupted."""
    configure_logging()
    settings = get_settings()
    runtime = WorkerRuntime(settings=settings)

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; initiating graceful shutdown", signum)
        runtime.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        runtime.start()
        runtime.wait()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received; shutting down worker")
        runtime.request_stop()
    except Exception as exc:
        logger.error("Worker process failed to start: %s", type(exc).__name__)
        runtime.stop()
        return 1

    runtime.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
