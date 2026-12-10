"""HTTP layer of the chat route, with fakes behind the service (no lifespan, no databases)."""
import pytest
from fastapi.testclient import TestClient

from fakes import chunk
from main import app
from services.chat_service import ChatService
from test_ports import FakeLLM, FakeRetriever


@pytest.fixture
def api():
    def build(answer: str, chunks: list) -> TestClient:
        app.state.chat_service = ChatService(FakeRetriever(chunks), FakeLLM(answer))
        return TestClient(app)
    yield build
    del app.state.chat_service


def test_chat_surfaces_an_invented_citation(api):
    """The response has to carry the check, or the report is a thing nobody can see."""
    client = api("Google built it [9].", [chunk("c1"), chunk("c2")])

    body = client.post("/api/v1/chat", json={"query": "who built it?"}).json()

    assert body["citation_check"]["out_of_range"] == [9]
    assert body["citation_check"]["ok"] is False
    assert body["citations"] == []
    assert body["answer"] == "Google built it [9]."  # reported, never rewritten


def test_chat_check_passes_when_the_citation_resolves_and_overlaps(api):
    client = api("The unrelated words matter [1].", [chunk("c1", text="unrelated words")])

    body = client.post("/api/v1/chat", json={"query": "q"}).json()

    assert body["citation_check"]["ok"] is True
    assert body["citation_check"]["valid"] == [1]
    assert body["citation_check"]["out_of_range"] == []
