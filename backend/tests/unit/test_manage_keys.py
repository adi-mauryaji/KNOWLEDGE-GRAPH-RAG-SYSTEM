"""The operator CLI, against the in-memory store: `python manage_keys.py ...`.

`run()` takes the store, so these exercise the real argument parsing and the real output
without a database. What is asserted is what an operator depends on: the key appears once
and only in `create`, `list` never shows it, and a revoke that changed nothing exits 1 - a
script that rotates keys has no other way to tell "revoked" from "that key did not exist".
"""
import pytest

from core.api_keys import prefix_of
from fakes import InMemoryApiKeyStore
from manage_keys import parse_args, run


@pytest.fixture
def store():
    return InMemoryApiKeyStore()


async def test_create_prints_the_key_once_and_says_it_will_not_be_shown_again(store, capsys):
    code = await run(parse_args(["create", "acme", "--label", "web app"]), store)
    out = capsys.readouterr().out

    assert code == 0
    key = next(word for word in out.split() if word.startswith("kgr_"))
    assert out.count(key) == 1
    assert "only time" in out and "Bearer" in out
    assert await store.tenant_for_key(key) == "acme", "the printed key is the one that works"
    assert [(k.tenant_id, k.label) for k in await store.list_keys()] == [("acme", "web app")]


async def test_list_shows_the_prefix_and_never_the_key(store, capsys):
    key = await store.create("acme", "web app")
    capsys.readouterr()

    assert await run(parse_args(["list"]), store) == 0
    out = capsys.readouterr().out

    assert key not in out
    assert prefix_of(key) in out
    assert "acme" in out and "web app" in out and "active" in out


async def test_list_can_be_scoped_to_one_tenant(store, capsys):
    await store.create("acme")
    await store.create("globex")

    await run(parse_args(["list", "--tenant", "acme"]), store)
    out = capsys.readouterr().out

    assert "acme" in out and "globex" not in out


async def test_list_says_so_when_there_is_nothing(store, capsys):
    assert await run(parse_args(["list"]), store) == 0
    assert capsys.readouterr().out.strip() == "no keys"


async def test_revoke_exits_zero_once_and_nonzero_afterwards(store, capsys):
    key = await store.create("acme")
    prefix = prefix_of(key)
    assert prefix

    assert await run(parse_args(["revoke", prefix]), store) == 0
    assert prefix in capsys.readouterr().out

    assert await run(parse_args(["revoke", prefix]), store) == 1
    assert prefix in capsys.readouterr().err, "the failure says which key, on stderr"
    assert await run(parse_args(["revoke", "ffffffffffff"]), store) == 1


async def test_a_revoked_key_is_still_listed_and_marked(store, capsys):
    key = await store.create("acme", "old laptop")
    prefix = prefix_of(key)
    assert prefix
    await run(parse_args(["revoke", prefix]), store)
    capsys.readouterr()

    await run(parse_args(["list"]), store)
    out = capsys.readouterr().out

    assert "revoked" in out and "old laptop" in out, "an audit needs what was once issued"


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        parse_args([])


@pytest.mark.parametrize("tenant", ["acme", "acme-web", "acme_1", "default", "a", "0" * 64])
def test_a_tenant_id_may_be_a_slug(tenant):
    assert parse_args(["create", tenant]).tenant == tenant


@pytest.mark.parametrize("tenant", ["../../etc", "acme/web", "Acme", "acme ", "", "a" * 65,
                                    "acme.web", "-acme", "acme$"])
def test_a_tenant_id_that_would_surprise_someone_is_refused(tenant):
    """A tenant id becomes a folder name in the blob store, a Neo4j property and the scope
    of every query, and it is typed by hand into this command exactly once - after which
    every document filed under the typo is invisible to the tenant without it.

    `LocalBlobStore` already refuses a key that would land outside its root, so this is
    hygiene rather than the thing standing between a tenant id and the filesystem: it
    exists so `Acme` and `acme` cannot quietly become two tenants.
    """
    with pytest.raises(SystemExit):
        parse_args(["create", tenant])
