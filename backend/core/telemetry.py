"""Stage timings for the query pipeline: ADR-003's tracing, on the standard library.

Why there is anything here at all: the end-to-end figure was the only latency anyone had, and
a question that takes 6.4 seconds says nothing about which of dense, BM25, graph, citation
expansion, fusion, reranking or the LLM spent it. ADR-022 closed the retrieval and reranking
levers on QUALITY grounds with no such breakdown to hand.

Why the standard library: the phase's budget bought no new library (decided 2026-12-10), and a
line a stage is what a laptop with one worker can actually read. The `Telemetry` port is the
seam - an OpenTelemetry adapter would satisfy it later without touching a service.

The adapter lives in `core/` and not beside the other adapters because observability has no
provider module to live in, and stdlib logging has no dependency to isolate.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator
from uuid import uuid4

from utils.logger import get_logger

logger = get_logger(__name__)

# The trace the current task is inside, so a question's stages can be read together. A
# ContextVar and not an attribute: `asyncio.gather` runs the retrievers concurrently, and each
# task gets its own copy of the context, so concurrent questions cannot share a trace by
# accident.
_CURRENT_TRACE: ContextVar[str | None] = ContextVar("kg_rag_trace", default=None)


class Span:
    """One stage, open. `set` is for the numbers that are only known once it has run."""

    def __init__(self, name: str, fields: dict[str, object]):
        self.name = name
        self.fields = fields

    def set(self, **fields: object) -> None:
        self.fields.update(fields)


class NullTelemetry:
    """Records nothing. The default, so no service needs `if self.telemetry is not None`."""

    @contextmanager
    def span(self, name: str, **fields: object) -> Iterator[Span]:
        yield Span(name, dict(fields))


class LogTelemetry:
    """A line a stage: `dense trace=1a2b3c 41.2ms top_k=40 found=37`.

    `emit` is injected rather than the logger being called directly, so a test can read the
    lines without capturing a logging handler, and so a caller that wants these somewhere
    other than the log - a file a run writes, say - has somewhere to point.
    """

    def __init__(self, emit: Callable[[str], None] | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.emit = emit if emit is not None else (lambda line: logger.info(f"trace {line}"))
        self.clock = clock

    @contextmanager
    def span(self, name: str, **fields: object) -> Iterator[Span]:
        span = Span(name, dict(fields))
        trace = _CURRENT_TRACE.get() or uuid4().hex[:8]
        token = _CURRENT_TRACE.set(trace)
        started = self.clock()
        try:
            yield span
        except Exception as error:
            span.set(error=type(error).__name__)
            raise
        finally:
            # In `finally`, so a stage that failed is still timed and still reported: the
            # slowest stage of a failed question is exactly the one worth seeing.
            elapsed = (self.clock() - started) * 1000
            _CURRENT_TRACE.reset(token)
            rendered = " ".join(f"{k}={v}" for k, v in span.fields.items())
            self.emit(f"{name} trace={trace} {elapsed:.1f}ms {rendered}".rstrip())
