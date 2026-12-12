"""The HTTP seam: `Authorization: Bearer <key>` decides which tenant a request is.

Before this, `get_tenant_id()` returned the same tenant to everyone, so the tenant_id
threaded through every adapter since ADR-003 was plumbing with no identity behind it: two
clients of the same deployment read one corpus. These tests are about that one function,
exercised through the real routes, because the dependency is only worth anything if every
route actually depends on it - which the last test asserts structurally.

The asymmetry worth naming: with AUTH_REQUIRED false, a request with NO key is the default
tenant, but a request with a WRONG key is 401, never the default tenant. A silent downgrade
would hand the demo corpus to a client whose key had a typo in it.
"""
import pytest
from fastapi.testclient import TestClient

from api import quotas, tenancy
from fakes import FakeJobQueue, InMemoryApiKeyStore, InMemoryDocumentRepository
from main import app
from test_ports import make_ingestion
from utils.config import Settings


def make_settings(**values) -> Settings:
    """Settings that ignore the repo's .env, so a developer's own AUTH_REQUIRED cannot
    decide what these tests assert.

    The dict unpack is deliberate: `_env_file` is pydantic-settings' private keyword, which
    the type checker does not know about - passed by name it is one more entry in the
    pyright baseline, as it is in five other test files.
    """
    return Settings(**{"_env_file": None, **values})


@pytest.fixture
def api(tmp_path, monkeypatch):
    """The real app with fake services behind it, and a settings object the test owns."""
    settings = make_settings()
    monkeypatch.setattr(tenancy, "get_settings", lambda: settings)
    # /upload is charged against a quota now (ADR-043); these tests are about auth,
    # so the quota reads the same settings object and stays off.
    monkeypatch.setattr(quotas, "get_settings", lambda: settings)
    repo, jobs = InMemoryDocumentRepository(), FakeJobQueue()
    keys = InMemoryApiKeyStore()
    app.state.ingestion_service = make_ingestion(tmp_path, repository=repo, jobs=jobs)
    app.state.api_keys = keys
    yield TestClient(app), keys, jobs, settings
    del app.state.ingestion_service
    del app.state.api_keys


def upload(client, headers=None):
    return client.post("/api/v1/upload", files={"file": ("a.pdf", b"%PDF", "application/pdf")},
                       headers=headers or {})


def test_a_request_with_no_key_is_the_default_tenant(api):
    """Today's behaviour, kept on purpose: the single-user demo and the eval harness do not
    carry a key, and turning this file on must not break them."""
    client, _, jobs, settings = api

    assert upload(client).status_code == 202
    assert jobs.jobs[0][2] == settings.DEFAULT_TENANT_ID


async def test_a_valid_key_makes_the_request_its_own_tenants(api):
    client, keys, jobs, _ = api
    key = await keys.create("acme", "acme web app")

    assert upload(client, {"Authorization": f"Bearer {key}"}).status_code == 202

    assert jobs.jobs[0][2] == "acme", "the upload was queued for the key's tenant"


async def test_a_wrong_key_is_refused_even_though_auth_is_not_required(api):
    client, keys, _, settings = api
    await keys.create("acme")
    assert settings.AUTH_REQUIRED is False

    response = upload(client, {"Authorization": "Bearer kgr_aabbccddeeff_not-a-real-secret"})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert "key" in response.json()["detail"].lower()


async def test_a_revoked_key_is_refused(api):
    client, keys, _, _ = api
    key = await keys.create("acme")
    from core.api_keys import prefix_of
    await keys.revoke(prefix_of(key))

    assert upload(client, {"Authorization": f"Bearer {key}"}).status_code == 401


def test_credentials_we_do_not_understand_are_refused_rather_than_ignored(api):
    """Anything in Authorization is a claim to be someone. We cannot resolve Basic or a
    JWT, and treating an unresolvable claim as "anonymous, so the default tenant" is the
    downgrade this whole file exists to prevent."""
    client, _, _, _ = api

    assert upload(client, {"Authorization": "Basic YWRtaW46aHVudGVyMg=="}).status_code == 401
    assert upload(client, {"Authorization": "Bearer"}).status_code == 401
    assert upload(client, {"Authorization": "kgr_aabbccddeeff_secret"}).status_code == 401


async def test_with_auth_required_a_request_without_a_key_is_refused(api):
    client, keys, jobs, settings = api
    settings.AUTH_REQUIRED = True
    key = await keys.create("acme")

    response = upload(client)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert jobs.jobs == [], "nothing was accepted"

    assert upload(client, {"Authorization": f"Bearer {key}"}).status_code == 202, "a key still works"


async def test_one_tenants_documents_are_invisible_to_another_over_http(api):
    """The deliverable, end to end: two keys, one deployment, two separate corpora."""
    client, keys, _, _ = api
    mine = {"Authorization": f"Bearer {await keys.create('acme')}"}
    yours = {"Authorization": f"Bearer {await keys.create('globex')}"}

    doc_id = upload(client, mine).json()["doc_id"]

    assert [d["doc_id"] for d in client.get("/api/v1/documents", headers=mine).json()] == [doc_id]
    assert client.get("/api/v1/documents", headers=yours).json() == []
    assert client.get(f"/api/v1/document/{doc_id}", headers=yours).status_code == 404
    assert client.get(f"/api/v1/document/{doc_id}", headers=mine).status_code == 200


async def test_a_key_is_refused_when_the_app_cannot_check_it(api):
    """An API built without a key store must fail closed. The alternative - ignore the key
    and serve the default tenant - is the same silent downgrade, arriving by misconfiguration
    instead of by typo."""
    client, keys, _, _ = api
    key = await keys.create("acme")
    del app.state.api_keys

    response = upload(client, {"Authorization": f"Bearer {key}"})
    app.state.api_keys = keys  # the fixture's teardown deletes it again

    assert response.status_code == 503


def test_every_tenant_scoped_route_depends_on_the_tenant():
    """A route that forgets `tenant_id: TenantId` reads another tenant's data or writes into
    it, and nothing else in the suite would notice: the route works, it is just unscoped.
    So the wiring itself is asserted, not only its behaviour on the routes tested above."""
    from fastapi.routing import APIRoute

    def dependency_calls(dependant):
        for sub in dependant.dependencies:
            yield sub.call
            yield from dependency_calls(sub)

    scoped = [r for r in app.routes if isinstance(r, APIRoute) and r.path.startswith("/api/v1")]
    assert len(scoped) >= 6, "the routes are registered, or this test asserts nothing"

    for route in scoped:
        assert tenancy.get_tenant_id in list(dependency_calls(route.dependant)), \
            f"{route.methods} {route.path} is not tenant-scoped"
