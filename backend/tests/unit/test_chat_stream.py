"""POST /chat/stream: the same answer as /chat, in pieces (ADR-045).

Three of these exist because the failure they describe is invisible from outside:

- the streamed answer and the awaited one must reach the SAME citations, or one question
  has two verdicts depending on which endpoint asked it;
- a citation marker split across two pieces (`[` then `1]`) must still resolve, because a
  provider splits on tokens and not on anything the parser recognises;
- a provider that dies mid-answer cannot be a 500 - the status is already 200 - so it has
  to arrive as an `error` event, or a client waiting for `done` hangs.
"""
import json

import pytest
from fastapi.testclient import TestClient

from api import quotas, tenancy
from fakes import InMemoryUsageStore, chunk
from main import app
from services.chat_service import ChatService
from test_ports import FakeLLM, FakeRetriever
from utils.config import Settings


def make_settings(**values) -> Settings:
    return Settings(**{"_env_file": None, **values})


@pytest.fixture
def api(monkeypatch):
    def build(llm: FakeLLM, chunks: list, **values):
        settings = make_settings(**values)
        monkeypatch.setattr(tenancy, "get_settings", lambda: settings)
        monkeypatch.setattr(quotas, "get_settings", lambda: settings)
        app.state.usage = InMemoryUsageStore()
        app.state.chat_service = ChatService(FakeRetriever(chunks), llm)
        return TestClient(app)
    yield build
    for attribute in ("chat_service", "usage"):
        if hasattr(app.state, attribute):
            delattr(app.state, attribute)


def events(response) -> list[tuple[str, dict]]:
    """Parse the SSE body back into (event, payload) pairs."""
    out = []
    for block in response.text.split("\n\n"):
        if not block.strip():
            continue
        name = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        out.append((name, data))
    return out


def ask(client, query="who built it?"):
    return client.post("/api/v1/chat/stream", json={"query": query})


def test_the_sources_arrive_before_the_first_token(api):
    """What streaming actually buys a RAG client: the passages are known the moment
    retrieval returns, while the answer takes seconds."""
    client = api(FakeLLM("Google built it [1].", pieces=["Google ", "built it [1]."]),
                 [chunk("c1", text="Google built it"), chunk("c2")])

    names = [name for name, _ in events(ask(client))]

    assert names[0] == "sources"
    assert names.count("delta") == 2
    assert names[-1] == "done"


def test_the_sources_event_numbers_them_as_the_model_saw_them(api):
    client = api(FakeLLM("x"), [chunk("c1"), chunk("c2")])

    _, payload = events(ask(client))[0]

    assert payload["chunks_retrieved"] == 2
    assert [s["n"] for s in payload["sources"]] == [1, 2]
    assert [s["chunk_id"] for s in payload["sources"]] == ["c1", "c2"]


def test_the_deltas_rebuild_the_answer_the_done_event_reports(api):
    """A client that kept every delta and one that only read `done` must agree."""
    client = api(FakeLLM("Google built it [1].", pieces=["Goo", "gle built", " it [1]."]),
                 [chunk("c1", text="Google built it")])

    parsed = events(ask(client))
    streamed = "".join(p["text"] for name, p in parsed if name == "delta")
    final = dict(parsed)["done"]

    assert streamed == final["answer"] == "Google built it [1]."


def test_a_marker_split_across_two_pieces_still_resolves(api):
    """The parser sees the whole answer, never the pieces - this is what guarantees it."""
    client = api(FakeLLM("Google built it [1].", pieces=["Google built it [", "1]."]),
                 [chunk("c1", text="Google built it")])

    final = dict(events(ask(client)))["done"]

    assert final["citation_check"]["valid"] == [1]
    assert final["citation_check"]["ok"] is True
    assert [c["chunk_id"] for c in final["citations"]] == ["c1"]


def test_streaming_and_awaiting_reach_the_same_citations(api):
    """If these ever differ, one question has two verdicts depending on the endpoint."""
    answer, chunks = "Google built it [9].", [chunk("c1"), chunk("c2")]
    client = api(FakeLLM(answer, pieces=["Google ", "built it [9]."]), chunks)

    awaited = client.post("/api/v1/chat", json={"query": "q"}).json()
    streamed = dict(events(ask(client)))["done"]

    assert streamed["answer"] == awaited["answer"]
    assert streamed["citation_check"]["out_of_range"] == awaited["citation_check"]["out_of_range"] == [9]
    assert streamed["citations"] == awaited["citations"] == []


def test_no_chunks_refuses_in_the_same_words_without_calling_the_llm(api):
    llm = FakeLLM("never used")
    client = api(llm, [])

    parsed = dict(events(ask(client)))

    assert parsed["done"]["answer"].startswith("I couldn't find relevant information")
    assert parsed["sources"]["sources"] == []
    assert llm.calls == [], "the model is not asked a question with no context"


def test_a_provider_that_dies_mid_answer_sends_an_error_event(api):
    """The status is 200 from the first byte, so this is the ONLY way to report it. A client
    watching for `done` would otherwise wait for an answer that is never coming."""
    client = api(FakeLLM("partial", pieces=["half ", "an ", "answer"], fail_after=2),
                 [chunk("c1")])

    response = ask(client)
    parsed = events(response)
    names = [name for name, _ in parsed]

    assert response.status_code == 200
    assert names.count("delta") == 2
    assert names[-1] == "error"
    assert "done" not in names
    assert "stopped early" in dict(parsed)["error"]["detail"]


def test_an_empty_query_is_still_a_400_and_not_a_stream(api):
    """Rejected before the response starts, so the status code is still available."""
    client = api(FakeLLM("x"), [chunk("c1")])

    assert client.post("/api/v1/chat/stream", json={"query": "   "}).status_code == 400


def test_the_stream_is_charged_to_the_same_budget_as_chat(api):
    """A streaming endpoint that was free would be the way around the quota."""
    client = api(FakeLLM("x"), [chunk("c1")], QUOTA_ENABLED=True, QUOTA_CHAT_PER_MINUTE=2)

    assert ask(client).status_code == 200
    assert client.post("/api/v1/chat", json={"query": "q"}).status_code == 200
    refused = ask(client)

    assert refused.status_code == 429, "the two endpoints share one chat budget"


def test_the_response_declares_itself_a_stream(api):
    client = api(FakeLLM("x"), [chunk("c1")])

    headers = ask(client).headers

    assert headers["content-type"].startswith("text/event-stream")
    assert headers["cache-control"] == "no-cache"
    assert headers["x-accel-buffering"] == "no", "or a proxy buffers the stream into one response"
