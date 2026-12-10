"""Retrying a provider's rate-limit refusal: one definition for every LLM caller here.

`graph/entity_extractor.py` grew this first, against the OpenAI-compatible client. Then the
answer-level evaluation needed the same thing against `google.generativeai`, which raises a
different class with a differently formatted body for the same 429, and learned it the hard
way: a 30-question run died at question 7 because nothing retried. The delay parsing and the
backoff live here so there is one of each.

Each caller keeps its own loop. The extractor's is synchronous and runs in a thread per chunk;
`acall_with_retry` is for a sequential async caller, where `RateLimiter.acquire` blocking the
event loop is the intended behaviour and not a bug (see `core/rate_limiter.py`).
"""
from __future__ import annotations

import asyncio
import re
from typing import Awaitable, Callable, TypeVar

from core.rate_limiter import RateLimiter
from utils.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T")

# A provider that refuses usually says how long to wait. Google says it twice and in two
# renderings - prose and the protobuf dump of `retry_delay` - and the OpenAI-compatible
# client passes the JSON body through; the protobuf one is rounded down to whole seconds.
RETRY_DELAY_PATTERNS = (
    re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s"),
    re.compile(r"retry in (\d+(?:\.\d+)?)s"),
    re.compile(r"retry_delay\s*\{\s*seconds:\s*(\d+(?:\.\d+)?)"),
)

# Matched by class name, because the two SDKs in this project do not share a base class and
# importing both here to catch them would make this module depend on every provider.
_RATE_LIMIT_CLASSES = frozenset({"RateLimitError", "ResourceExhausted", "TooManyRequests"})

# Above this, a refusal is a quota cap and not a pace, so waiting it out is not a strategy:
# a per-minute limit asks for seconds, a per-day one for the hours left in the day. Measured
# 2026-12-10, when the free tier's 500 requests a day ran out and Google asked for 69695 s.
UNWAITABLE_DELAY = 600.0


def is_rate_limit(error: BaseException) -> bool:
    """True only for a refusal that waiting can fix.

    Deliberately strict: anything looser - a "429" anywhere in the message, say - would retry
    failures that will never succeed, and a run would spend its attempts on them. A new
    provider belongs in `_RATE_LIMIT_CLASSES` as a decision, not as a lucky match.
    """
    if type(error).__name__ in _RATE_LIMIT_CLASSES:
        return True
    return 429 in (getattr(error, "status_code", None), getattr(error, "code", None))


def requested_delay(error: BaseException) -> float | None:
    """What the server actually asked for, unclamped, or None if it named no delay.

    Unclamped because the caller needs the raw figure to tell a pace from a cap: clamping it
    first turns "come back in 19 hours" into "come back in 70 seconds", which is the mistake
    that spent three attempts on a daily quota. The longest of the candidates, because Google
    states the same delay twice and rounds one of them down - obeying the shorter would walk
    straight back into the ceiling.
    """
    candidates: list[float] = []
    headers = getattr(getattr(error, "response", None), "headers", None)
    if headers is not None:
        raw = headers.get("retry-after")
        if raw:
            try:
                candidates.append(float(raw))
            except (TypeError, ValueError):
                pass
    text = str(error)
    for pattern in RETRY_DELAY_PATTERNS:
        found = pattern.search(text)
        if found:
            candidates.append(float(found.group(1)))
    return max(candidates) if candidates else None


def retry_after(error: BaseException, attempt: int, max_wait: float) -> float:
    """Seconds to wait: what the server asked for, else exponential backoff; capped."""
    asked = requested_delay(error)
    wait = asked if asked is not None else 2.0 * 2 ** attempt
    return min(max(wait, 0.0), max_wait)


async def acall_with_retry(call: Callable[[], Awaitable[T]], *, limiter: RateLimiter,
                           retries: int, max_wait: float, label: str = "LLM") -> T:
    """Claim a slot, call, and retry a rate limit `retries` times; anything else propagates.

    Every attempt claims a slot, so a retry is paced like any other call, and the penalty
    holds back the calls that follow it too - the quota is per key, not per call site.
    """
    attempts = max(1, retries + 1)
    for attempt in range(1, attempts + 1):
        limiter.acquire()
        try:
            return await call()
        except Exception as error:
            if attempt == attempts or not is_rate_limit(error):
                raise
            asked = requested_delay(error)
            if asked is not None and asked > UNWAITABLE_DELAY:
                logger.error(f"{label} refused for {asked:.0f}s: a cap, not a pace; "
                             f"not retrying")
                raise
            delay = retry_after(error, attempt, max_wait)
            limiter.penalise(delay)
            logger.warning(f"{label} rate limited on attempt {attempt}/{attempts}; "
                           f"waiting {delay:.1f}s")
            await asyncio.sleep(delay)
    raise AssertionError("unreachable: the loop returns or raises")
