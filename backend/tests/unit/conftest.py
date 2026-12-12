"""Fixtures shared by the tests that need a real Postgres.

The Postgres run uses a fresh `<POSTGRES_DB>_test` database migrated to both heads (ours and
Procrastinate's); at the end our branch goes back to base and the database is dropped. It is
session-scoped and shared, so every file that asks for it gets the same database - two copies
of this fixture in two modules would each drop and recreate the database the other is using.
"""
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import sql

from db.session import ALEMBIC_INI
from utils.config import get_settings


def _alembic(url, revision, action):
    cfg = Config(str(ALEMBIC_INI))
    cfg.attributes["url"] = url
    # env.py calls asyncio.run(); keep it off any running event loop
    with ThreadPoolExecutor(1) as pool:
        pool.submit(getattr(command, action), cfg, revision).result()


def _admin(statement: sql.Composed, admin_url: str) -> None:
    with psycopg.connect(admin_url, autocommit=True, connect_timeout=3) as conn:
        conn.execute(statement)


@pytest.fixture(scope="session")
def postgres_url():
    app_url = get_settings().database_url
    url = app_url.set(database=f"{app_url.database}_test")
    admin = app_url.set(drivername="postgresql").render_as_string(hide_password=False)
    name = sql.Identifier(str(url.database))
    try:
        _admin(sql.SQL("drop database if exists {} with (force)").format(name), admin)
        _admin(sql.SQL("create database {}").format(name), admin)
    except psycopg.OperationalError as e:
        pytest.skip(f"Postgres not reachable: {e}")
    _alembic(url, "heads", "upgrade")
    yield url
    _alembic(url, "kgrag@base", "downgrade")  # our branch; Procrastinate's SQL migrations are one-way
    _admin(sql.SQL("drop database {} with (force)").format(name), admin)


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.integration)])
def backend(request):
    """None for the in-memory adapter, the test database's URL for the Postgres one."""
    return request.getfixturevalue("postgres_url") if request.param == "postgres" else None
