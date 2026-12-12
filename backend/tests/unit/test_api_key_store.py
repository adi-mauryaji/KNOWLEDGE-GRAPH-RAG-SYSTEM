"""Contract tests for the ApiKeyStore port: the same tests run against the in-memory fake
and against Postgres (the arrangement test_document_repository.py uses).

Every test here asserts the positive case in the same breath as the negative one. A test
that only checks "the wrong key resolves to nothing" also passes when `create` wrote nothing
at all, and an auth test that passes vacuously is worse than no auth test: it reads as proof.
"""
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from core.api_keys import mint, prefix_of
from db.api_key_store import PostgresApiKeyStore
from db.session import create_session_factory
from fakes import InMemoryApiKeyStore


@pytest.fixture
async def store(backend):
    if backend is None:
        yield InMemoryApiKeyStore()
        return
    engine = create_async_engine(backend)
    yield PostgresApiKeyStore(create_session_factory(engine))
    await engine.dispose()


def tenant() -> str:
    return f"t-{uuid.uuid4()}"


async def test_a_created_key_resolves_to_the_tenant_it_was_made_for(store):
    mine = tenant()

    key = await store.create(mine, label="acme web app")

    assert await store.tenant_for_key(key) == mine
    assert prefix_of(key) is not None, "a key the store minted is a key the parser recognises"


async def test_keys_do_not_cross_tenants(store):
    mine, yours = tenant(), tenant()

    my_key = await store.create(mine)
    your_key = await store.create(yours)

    assert await store.tenant_for_key(my_key) == mine
    assert await store.tenant_for_key(your_key) == yours
    assert my_key != your_key


async def test_a_key_the_store_never_issued_resolves_to_nothing(store):
    issued = await store.create(tenant())

    assert await store.tenant_for_key(mint().key) is None, "well-formed, but not ours"
    assert await store.tenant_for_key("not-a-key") is None
    assert await store.tenant_for_key("") is None
    # the prefix of a real key is public-ish (it travels in logs); it must not authenticate
    assert await store.tenant_for_key(f"kgr_{prefix_of(issued)}_wrong-secret") is None
    assert await store.tenant_for_key(issued) is not None, "and the real one still works"


async def test_a_revoked_key_stops_working_at_once(store):
    mine = tenant()
    key = await store.create(mine)
    assert await store.tenant_for_key(key) == mine

    assert await store.revoke(prefix_of(key)) is True
    assert await store.tenant_for_key(key) is None

    assert await store.revoke(prefix_of(key)) is False, "revoking twice is not a second success"
    assert await store.revoke("ffffffffffff") is False


async def test_revoking_one_key_leaves_the_tenants_others_alone(store):
    mine = tenant()
    first, second = await store.create(mine, "laptop"), await store.create(mine, "server")

    await store.revoke(prefix_of(first))

    assert await store.tenant_for_key(first) is None
    assert await store.tenant_for_key(second) == mine


async def test_list_shows_the_handle_and_the_label_but_never_the_key(store):
    mine, yours = tenant(), tenant()
    key = await store.create(mine, "acme web app")
    await store.create(yours, "someone else")

    listed = await store.list_keys(mine)

    assert [(k.prefix, k.tenant_id, k.label, k.active) for k in listed] == \
        [(prefix_of(key), mine, "acme web app", True)]
    assert all(key not in str(k) for k in listed), "the key itself is not in the listing"
    assert listed[0].created_at is not None

    await store.revoke(prefix_of(key))
    assert [k.active for k in await store.list_keys(mine)] == [False], "revoked, still listed"


async def test_list_without_a_tenant_is_the_operators_whole_view(store):
    mine, yours = tenant(), tenant()
    await store.create(mine)
    await store.create(yours)

    everyone = {k.tenant_id for k in await store.list_keys()}

    assert {mine, yours} <= everyone


@pytest.mark.integration
async def test_the_key_itself_is_nowhere_in_the_database(postgres_url):
    """The claim the whole design rests on: a stolen dump is not a list of credentials.
    Asserted against every column of the table as text, not against the columns we expect.
    """
    engine = create_async_engine(postgres_url)
    store = PostgresApiKeyStore(create_session_factory(engine))
    key = await store.create(tenant(), "stolen dump test")
    secret = key.split("_", 2)[2]

    async with engine.connect() as conn:
        dump = "\n".join(
            str(row) for row in (await conn.execute(text("select * from api_keys"))).all())
    await engine.dispose()

    prefix = prefix_of(key)
    assert dump, "the row is there, or this test proves nothing"
    assert key not in dump
    assert secret not in dump
    assert prefix and prefix in dump, "only the lookup handle, which is not the secret"
