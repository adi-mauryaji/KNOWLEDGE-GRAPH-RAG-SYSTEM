"""Postgres engine, sessions and the startup schema check."""
from pathlib import Path

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

ALEMBIC_INI = Path(__file__).resolve().parents[1] / "alembic.ini"


def create_engine(url: URL) -> AsyncEngine:
    return create_async_engine(url, pool_pre_ping=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


def expected_revision() -> str | None:
    return ScriptDirectory.from_config(Config(str(ALEMBIC_INI))).get_current_head()


async def check_schema(engine: AsyncEngine) -> None:
    """Refuse to start when Postgres is unreachable or not migrated to the code's revision."""
    try:
        async with engine.connect() as conn:
            current = await conn.run_sync(
                lambda sync_conn: MigrationContext.configure(sync_conn).get_current_revision()
            )
    except OperationalError as e:
        raise RuntimeError(
            f"Postgres is not reachable at {engine.url.host}:{engine.url.port} ({e.orig}). "
            "Start the kg-rag-postgres container."
        ) from e
    head = expected_revision()
    if current != head:
        raise RuntimeError(
            f"Database schema is at revision {current}, the code expects {head}. "
            "Run: cd backend && alembic upgrade head"
        )
