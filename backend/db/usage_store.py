"""Postgres adapter for the UsageStore port: one atomic statement per counted request (ADR-043).

The whole point of this file is the single `INSERT ... ON CONFLICT DO UPDATE ... RETURNING`.
A quota implemented as a SELECT then an UPDATE is wrong in a way no single-threaded test can
show: two requests that arrive together both read `limit - 1`, both decide they are inside
the budget, and both are served. Postgres serialises the upsert on the primary key, so the
count a caller gets back is its own place in the queue and nothing is lost under load.
"""
from datetime import datetime

from sqlalchemy import delete
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from db.models import UsageCounterRow


class PostgresUsageStore:

    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self.sessions = sessions

    async def increment(self, tenant_id: str, bucket: str, window_seconds: int,
                        window_start: datetime) -> int:
        """Adds one to this window and returns the count including this call."""
        statement = insert(UsageCounterRow).values(
            tenant_id=tenant_id, bucket=bucket, window_seconds=window_seconds,
            window_start=window_start, count=1,
        ).on_conflict_do_update(
            # The constraint is named rather than inferred from the columns so that a
            # future column added to the primary key cannot silently turn this upsert
            # into a plain insert that raises on the second request of a window.
            constraint="usage_counters_pkey",
            set_={"count": UsageCounterRow.__table__.c.count + 1},
        ).returning(UsageCounterRow.__table__.c.count)
        async with self.sessions.begin() as session:
            return (await session.scalars(statement)).one()

    async def prune(self, older_than: datetime) -> int:
        """Drops closed windows. A minute window is 1440 rows a day per tenant per bucket,
        so without this the table is a slow leak rather than a bounded one."""
        async with self.sessions.begin() as session:
            result = await session.execute(
                delete(UsageCounterRow).where(UsageCounterRow.window_start < older_than))
            return result.rowcount or 0
