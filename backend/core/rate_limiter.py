"""Spacing calls to stay under a provider's requests-per-minute ceiling.

Moved here from `graph/entity_extractor.py` when the answer-level evaluation needed the same
pacing against the same per-key quota. One definition, two callers.

It is deliberately synchronous. The extractor calls it from threads, and the evaluation calls
it from a sequential async CLI where blocking is the point - there is no concurrency to
preserve, and an `asyncio.sleep` version would only add a second implementation to keep right.
"""
import threading
import time


class RateLimiter:
    """Spaces LLM calls to stay under a requests-per-minute ceiling; rpm <= 0 disables it.

    Shared by every extraction thread of a document, because the quota is per API key,
    not per thread. A 429 that slips through still pushes the whole schedule back.
    """

    def __init__(self, rpm: int):
        self._interval = 60.0 / rpm if rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def acquire(self) -> None:
        """Claim the next slot, then sleep until it (outside the lock, so callers don't queue)"""
        if self._interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_slot - now)
            self._next_slot = max(now, self._next_slot) + self._interval
        if wait > 0:
            time.sleep(wait)

    def penalise(self, seconds: float) -> None:
        """Hold every slot back by at least `seconds`, after a limit we did not predict"""
        with self._lock:
            self._next_slot = max(self._next_slot, time.monotonic() + seconds)
