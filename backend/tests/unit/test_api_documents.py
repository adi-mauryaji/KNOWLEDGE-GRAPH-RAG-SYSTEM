"""HTTP layer of the document routes, with fake adapters behind the service (no lifespan, no databases)."""
import pytest
from fastapi.testclient import TestClient

from fakes import FakeJobQueue, InMemoryDocumentRepository
from main import app
from test_ports import make_ingestion


@pytest.fixture
def api(tmp_path):
    repo, jobs = InMemoryDocumentRepository(), FakeJobQueue()
    app.state.ingestion_service = make_ingestion(tmp_path, repository=repo, jobs=jobs)
    yield TestClient(app), jobs
    del app.state.ingestion_service


def test_upload_returns_202_and_the_status_endpoint_shows_queued_stages(api):
    client, jobs = api
    response = client.post("/api/v1/upload", files={"file": ("a.pdf", b"%PDF", "application/pdf")})

    assert response.status_code == 202
    body = response.json()
    assert (body["status"], body["job_id"]) == ("queued", 1)
    assert jobs.jobs[0][1:] == (body["doc_id"], "default")

    status = client.get(f"/api/v1/document/{body['doc_id']}")
    assert status.status_code == 200
    assert [(s["stage"], s["status"]) for s in status.json()["stages"]] == [
        ("parse", "pending"), ("chunk", "pending"), ("embed", "pending"), ("extract", "pending")]
    assert status.json()["job"]["id"] == 1
    assert [d["doc_id"] for d in client.get("/api/v1/documents").json()] == [body["doc_id"]]


def test_bad_requests_are_rejected(api):
    client, jobs = api
    assert client.post("/api/v1/upload", files={"file": ("a.txt", b"x", "text/plain")}).status_code == 400
    assert client.get("/api/v1/document/not-a-uuid").status_code == 422
    assert client.get("/api/v1/document/01a23b76-0000-7000-8000-000000000000").status_code == 404
    assert client.delete("/api/v1/document/not-a-uuid").status_code == 422
    assert jobs.jobs == []


def test_upload_over_the_size_limit_is_rejected(api, monkeypatch):
    from api.routes import documents
    from utils.config import Settings
    client, jobs = api
    monkeypatch.setattr(documents, "get_settings", lambda: Settings(_env_file=None, MAX_FILE_SIZE_MB=0))

    response = client.post("/api/v1/upload", files={"file": ("a.pdf", b"%PDF", "application/pdf")})

    assert response.status_code == 413 and "Max 0 MB" in response.json()["detail"]
    assert jobs.jobs == []
