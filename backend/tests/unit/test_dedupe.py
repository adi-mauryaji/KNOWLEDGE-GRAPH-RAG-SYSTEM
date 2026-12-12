"""Uploading the same bytes twice (ADR-044), through the real route.

`documents.file_hash` has been computed and stored since ADR-008 and read by nothing, so
`POST /upload` happily made a second document out of a file the tenant already had - and
gave it a NEW doc_id, which is how `q16`'s doc_id moved under the golden set between two
re-ingestions. The hash is now taken at upload, from the bytes in hand, and checked.

The test that matters most is the tenant one: a dedupe check that crossed tenants would
tell one client that another holds a file, and hand them its doc_id.
"""
import pytest
from fastapi.testclient import TestClient

from api import quotas, tenancy
from core.file_hash import content_hash
from fakes import FakeJobQueue, InMemoryApiKeyStore, InMemoryDocumentRepository
from main import app
from test_ports import make_ingestion
from utils.config import Settings

PAPER = b"%PDF-1.4 a paper"
OTHER = b"%PDF-1.4 a different paper"


def make_settings(**values) -> Settings:
    """Settings that ignore the repo's .env. The dict unpack keeps pydantic-settings'
    private `_env_file` keyword out of pyright's way, as in test_auth.py - and `**values`
    is what widens the dict so the type checker does not read every field as None."""
    return Settings(**{"_env_file": None, **values})


@pytest.fixture
def api(tmp_path, monkeypatch):
    settings = make_settings()
    monkeypatch.setattr(tenancy, "get_settings", lambda: settings)
    monkeypatch.setattr(quotas, "get_settings", lambda: settings)
    repo, jobs, keys = InMemoryDocumentRepository(), FakeJobQueue(), InMemoryApiKeyStore()
    app.state.ingestion_service = make_ingestion(tmp_path, repository=repo, jobs=jobs)
    app.state.api_keys = keys
    yield TestClient(app), repo, jobs, keys
    del app.state.ingestion_service
    del app.state.api_keys


def send(client, data=PAPER, name="paper.pdf", headers=None):
    return client.post("/api/v1/upload", files={"file": (name, data, "application/pdf")},
                       headers=headers or {})


def test_the_same_bytes_twice_is_409_naming_the_document_already_held(api):
    client, _, _, _ = api
    first = send(client)
    assert first.status_code == 202
    doc_id = first.json()["doc_id"]

    again = send(client, name="a-different-name.pdf")

    assert again.status_code == 409
    assert doc_id in again.json()["detail"]
    assert "paper.pdf" in again.json()["detail"], "names the file it already holds"
    assert again.headers["Location"] == f"/api/v1/document/{doc_id}"


def test_a_duplicate_upload_stores_nothing_at_all(api):
    """Not just "no second row": no blob and no job either. A refused upload that still
    queued a pipeline would process a file no document row points at."""
    client, repo, jobs, _ = api
    send(client)

    assert send(client).status_code == 409

    assert len(repo.documents) == 1
    assert len(jobs.jobs) == 1


def test_a_different_file_is_accepted(api):
    """The check must be the bytes, not the name: same name, different content, two documents."""
    client, repo, _, _ = api

    assert send(client, PAPER).status_code == 202
    assert send(client, OTHER).status_code == 202

    assert len(repo.documents) == 2
    assert {m.file_hash for _, m in repo.documents.values()} == {content_hash(PAPER),
                                                                 content_hash(OTHER)}


@pytest.mark.asyncio
async def test_two_tenants_may_each_hold_the_same_paper(api):
    """The isolation case. Two clients of one deployment uploading the same public PDF must
    each get their own document - and neither may learn that the other has it."""
    client, repo, _, keys = api
    mine = {"Authorization": f"Bearer {await keys.create('alpha')}"}
    theirs = {"Authorization": f"Bearer {await keys.create('beta')}"}

    first = send(client, headers=mine)
    second = send(client, headers=theirs)

    assert (first.status_code, second.status_code) == (202, 202)
    assert first.json()["doc_id"] != second.json()["doc_id"]
    assert {owner for owner, _ in repo.documents.values()} == {"alpha", "beta"}


def test_deleting_it_is_how_you_upload_it_again(api):
    """The 409 tells the caller to delete first, so that path has to work - and the new
    document is a NEW doc_id, which is the thing a golden set has to be re-pinned to."""
    client, _, _, _ = api
    doc_id = send(client).json()["doc_id"]
    assert send(client).status_code == 409

    assert client.delete(f"/api/v1/document/{doc_id}").status_code in (200, 204)
    again = send(client)

    assert again.status_code == 202
    assert again.json()["doc_id"] != doc_id


def test_the_fingerprint_exists_before_the_worker_has_run(api):
    """The whole point of moving it off the parse stage: the answer to "do I have this?"
    cannot arrive after the work it was meant to avoid."""
    client, repo, jobs, _ = api

    doc_id = send(client).json()["doc_id"]

    _, meta = repo.documents[doc_id]
    assert meta.status == "processing", "the pipeline has not run"
    assert meta.file_hash == content_hash(PAPER)
