"""Contract tests for the UsageStore port, in-memory and against Postgres (ADR-043).

The last test is the reason this file exists at all. A quota implemented as a SELECT then
an UPDATE passes every single-threaded test in this file and still leaks under load: two
requests that arrive together both read `limit - 1`, both decide they are inside the budget,
and both are served. Only concurrent callers against a real database can show the
difference, so one test fires them.
"""
import asyncio
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from core.quota import DAY, MINUTE, window_start
from db.session import create_session_factory
from db.usage_store import PostgresUsageStore
from fakes import InMemoryUsageStore

NOW = datetime(2026, 12, 13, 10, 30, 45, tzinfo=timezone.utc)


@pytest.fixture
async def store(backend):
    if backend is None:
        yield InMemoryUsageStore()
        return
    engine = create_async_engine(backend)
    yield PostgresUsageStore(create_session_factory(engine))
    await engine.dispose()


def tenant() -> str:
    return f"t-{uuid.uuid4()}"


async def test_the_count_returned_includes_the_call_that_asked(store):
    """Every caller depends on this: a store that returned the count BEFORE the increment
    would let exactly one request past every limit."""
    mine, start = tenant(), window_start(NOW, MINUTE)

    counts = [await store.increment(mine, "chat", MINUTE, start) for _ in range(3)]

    assert counts == [1, 2, 3]


async def test_each_window_counts_on_its_own(store):
    mine = tenant()

    await store.increment(mine, "chat", MINUTE, window_start(NOW, MINUTE))
    await store.increment(mine, "chat", MINUTE, window_start(NOW, MINUTE))
    next_minute = await store.increment(mine, "chat", MINUTE,
                                        window_start(NOW + timedelta(minutes=1), MINUTE))

    assert next_minute == 1, "a new window starts from zero"
    assert await store.increment(mine, "chat", DAY, window_start(NOW, DAY)) == 1, \
        "the day window is a different counter, not a continuation of the minute's"


async def test_buckets_and_tenants_do_not_bleed_into_each_other(store):
    mine, theirs, start = tenant(), tenant(), window_start(NOW, MINUTE)

    await store.increment(mine, "chat", MINUTE, start)
    await store.increment(mine, "chat", MINUTE, start)

    assert await store.increment(mine, "upload", MINUTE, start) == 1, "another bucket"
    assert await store.increment(theirs, "chat", MINUTE, start) == 1, "another tenant"


async def test_pruning_drops_closed_windows_and_keeps_open_ones(store):
    mine = tenant()
    old = window_start(NOW - timedelta(days=3), MINUTE)
    recent = window_start(NOW, MINUTE)
    await store.increment(mine, "chat", MINUTE, old)
    await store.increment(mine, "chat", MINUTE, recent)

    await store.prune(NOW - timedelta(hours=48))

    assert await store.increment(mine, "chat", MINUTE, old) == 1, "the closed window is gone"
    assert await store.increment(mine, "chat", MINUTE, recent) == 2, "the open one survived"


@pytest.mark.integration
async def test_concurrent_increments_lose_nothing(postgres_url):
    """The one claim a dict cannot support, and the whole reason the adapter is a single
    `INSERT ... ON CONFLICT DO UPDATE ... RETURNING`: twenty callers at once must receive
    twenty DIFFERENT places in the queue. A read-then-write adapter returns duplicates
    here, and in production that is a quota that silently serves too much."""
    engine = create_async_engine(postgres_url)
    try:
        store = PostgresUsageStore(create_session_factory(engine))
        mine, start = tenant(), window_start(NOW, MINUTE)

        counts = await asyncio.gather(*(store.increment(mine, "chat", MINUTE, start)
                                        for _ in range(20)))

        assert sorted(counts) == list(range(1, 21)), \
            f"lost or duplicated increments: {sorted(counts)}"
    finally:
        await engine.dispose()
