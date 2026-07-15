"""Wall-clock timing helpers for pipeline steps and substeps."""

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from typing import Callable, Iterator, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable)


def format_duration(seconds: float) -> str:
    """Format seconds as a human-readable duration string."""
    if seconds < 0.001:
        return f"{seconds * 1_000_000:.0f}us"
    if seconds < 1.0:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(seconds, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)}m {secs:.1f}s"
    hours, minutes = divmod(minutes, 60.0)
    return f"{int(hours)}h {int(minutes)}m {secs:.0f}s"


@contextmanager
def timed_block(label: str, *, log: logging.Logger | None = None) -> Iterator[None]:
    """Log start/finish and elapsed time for a code block."""
    log = log or logger
    t0 = time.perf_counter()
    log.info("[timing] START %s", label)
    try:
        yield
    except Exception:
        elapsed = time.perf_counter() - t0
        log.error("[timing] FAILED %s after %s", label, format_duration(elapsed))
        raise
    else:
        elapsed = time.perf_counter() - t0
        log.info("[timing] DONE  %s in %s", label, format_duration(elapsed))


def timed_function(label: str | None = None) -> Callable[[F], F]:
    """Decorator that logs wall time for a function call."""

    def decorator(fn: F) -> F:
        block_label = label or fn.__name__

        @wraps(fn)
        def wrapper(*args, **kwargs):
            with timed_block(block_label):
                return fn(*args, **kwargs)

        return wrapper  # type: ignore[misc]

    return decorator


@dataclass
class StepTimer:
    """Collect per-step timings for a pipeline run and emit a summary."""

    records: list[tuple[str, float, str]] = field(default_factory=list)
    _pipeline_start: float = field(default_factory=time.perf_counter)

    @contextmanager
    def step(self, label: str, *, log: logging.Logger | None = None) -> Iterator[None]:
        log = log or logger
        t0 = time.perf_counter()
        log.info("[timing] START %s", label)
        try:
            yield
        except Exception:
            elapsed = time.perf_counter() - t0
            self.records.append((label, elapsed, "FAILED"))
            log.error("[timing] FAILED %s after %s", label, format_duration(elapsed))
            raise
        else:
            elapsed = time.perf_counter() - t0
            self.records.append((label, elapsed, "done"))
            log.info("[timing] DONE  %s in %s", label, format_duration(elapsed))

    def skip(self, label: str, *, reason: str = "cached", log: logging.Logger | None = None) -> None:
        log = log or logger
        self.records.append((label, 0.0, f"skipped ({reason})"))
        log.info("[timing] SKIP  %s (%s)", label, reason)

    def log_summary(self, *, log: logging.Logger | None = None, title: str = "Pipeline timing summary") -> None:
        log = log or logger
        total = time.perf_counter() - self._pipeline_start
        active = sum(elapsed for _label, elapsed, status in self.records if status == "done")

        log.info("=" * 80)
        log.info(title)
        log.info("-" * 80)
        for step_label, elapsed, status in self.records:
            if status == "done":
                log.info("  %-48s %10s", step_label, format_duration(elapsed))
            else:
                log.info("  %-48s %s", step_label, status)
        log.info("-" * 80)
        log.info("  Active step time: %s", format_duration(active))
        log.info("  Total wall time:  %s", format_duration(total))
        log.info("=" * 80)
