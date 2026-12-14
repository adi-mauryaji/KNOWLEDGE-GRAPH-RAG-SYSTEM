"""Every page renders, against stub data rather than a running stack.

The frontend had no test of its own while the backend had 580. What it had was
a habit: each page was checked by hand, in a browser, against the live Docker
stack - which is how `st.iframe` was handed a file path for weeks without
anyone noticing it drew nothing (ADR-049).

These run headlessly with `st.testing.v1.AppTest` and no backend at all: every
call that would leave the process is replaced by a stub, so the suite is about
the pages and never about whether Postgres is up. That also makes it CI's to
run, which a test needing five containers would not be.

The entry point is `app.py` in every case, with `switch_page` for the rest.
That is how the app runs - `st.page_link` on the home page resolves against
the entry script, so a page opened directly as its own entry point is not the
app, and would fail for a reason the app does not have.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")

DOCUMENTS: list[dict[str, Any]] = [
    {
        "doc_id": "11111111-1111-7111-8111-111111111111",
        "filename": "chevron-v-nrdc-1984.pdf",
        "status": "completed",
        "total_pages": 30,
        "total_chunks": 60,
        "entities_extracted": 483,
        "error_message": None,
    },
    {
        "doc_id": "22222222-2222-7222-8222-222222222222",
        "filename": "bert.pdf",
        "status": "completed",
        "total_pages": 16,
        "total_chunks": 57,
        "entities_extracted": 867,
        "error_message": None,
    },
    {
        "doc_id": "33333333-3333-7333-8333-333333333333",
        "filename": "half-ingested.pdf",
        "status": "processing",
        "total_pages": 4,
        "total_chunks": 0,
        "entities_extracted": 0,
        "error_message": None,
    },
]

NODES = [
    {"id": "n1", "name": "Chevron", "type": "Organization"},
    {"id": "n2", "name": "Stevens", "type": "Person"},
    {"id": "n3", "name": "deference", "type": "Concept"},
]


class StubClient:
    """Stands in for `APIClient`, and records what the pages asked it for."""

    def __init__(self) -> None:
        self.graph_calls: list[tuple] = []
        self.deleted: list[str] = []

    def get_graph(self, doc_id=None, entity_type=None, limit=100) -> dict:
        self.graph_calls.append((doc_id, entity_type, limit))
        nodes = [n for n in NODES if entity_type is None or n["type"] == entity_type]
        return {"nodes": nodes[:limit], "edges": []}

    def document_status(self, doc_id: str) -> dict:
        document = next(d for d in DOCUMENTS if d["doc_id"] == doc_id)
        return {
            "document": document,
            "stages": [{"stage": "parse", "status": "done", "error": None}],
            "job": {"id": 1, "status": "succeeded", "attempts": 1},
        }

    def delete_document(self, doc_id: str) -> dict:
        self.deleted.append(doc_id)
        return {"status": "deleted", "doc_id": doc_id}


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> StubClient:
    """Replace every call that leaves the process.

    The pages do `from utils.data import documents`, which is resolved while the
    page script runs - so patching the attribute on the module is enough, and no
    page needs to know it is being tested.
    """
    import utils.data as data

    client = StubClient()
    monkeypatch.setattr(data, "documents", lambda: DOCUMENTS)
    monkeypatch.setattr(data, "backend_is_up", lambda: True)
    monkeypatch.setattr(data, "forget_documents", lambda: None)
    monkeypatch.setattr(data, "client", lambda: client)
    return client


def open_page(page: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    if page is not None:
        at.switch_page(page)
        at.run()
    return at


PAGES = ["app_pages/home.py", "app_pages/upload.py", "app_pages/chat.py", "app_pages/graph.py"]


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(stub: StubClient, page: str) -> None:
    at = open_page(page)
    assert not at.exception, [e.value for e in at.exception]


def test_a_dead_backend_stops_the_app_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The check lives in the entry script so it is reported once, not per page."""
    import utils.data as data

    monkeypatch.setattr(data, "backend_is_up", lambda: False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.error, "a backend that is down must be said so, not rendered around"
    assert not at.metric, "nothing should be drawn behind the error"


def test_overview_counts_mentions_not_entities(stub: StubClient) -> None:
    """Summing the API's per-document counts counts an entity once per document,
    so the figure is mentions. Labelling it "Entities" overstates the graph."""
    at = open_page("app_pages/home.py")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Entity mentions"] == f"{483 + 867:,}"
    assert "Entities" not in metrics
    assert metrics["Documents"] == "3"
    assert metrics["Still ingesting"] == "1"


def test_documents_table_holds_every_document_and_its_actions(stub: StubClient) -> None:
    at = open_page("app_pages/upload.py")
    table = at.dataframe[0].value
    assert list(table["Document"]) == [d["filename"] for d in DOCUMENTS]
    assert table["Status"].tolist() == ["Indexed", "Indexed", "Ingesting"]
    # Every row offers both actions; the delete path is the one the backend's
    # 409 tells the user to take (ADR-044), so it must exist on every row.
    assert all(len(actions) == 2 for actions in table["Actions"])


def test_graph_draws_only_when_asked_and_in_one_document(stub: StubClient) -> None:
    at = open_page("app_pages/graph.py")
    assert not at.get("iframe"), "the layout is expensive; it waits to be asked for"

    at.button[0].click().run()
    frames = at.get("iframe")
    assert len(frames) == 1
    # A path would be read as a URL and fetched from the Streamlit server, which
    # serves no such file: the markup itself has to be in the frame (ADR-049).
    assert frames[0].proto.srcdoc.startswith("<html")
    assert frames[0].proto.src == ""
    assert "Chevron" in frames[0].proto.srcdoc


def test_graph_sends_the_filters_to_the_api(stub: StubClient) -> None:
    """`entity_type` and `limit` are the endpoint's parameters. The page sent
    neither until ADR-050, so every draw was the same arbitrary hundred."""
    at = open_page("app_pages/graph.py")
    # No endpoint lists the entity types in use, so the control is filled from
    # what a draw returned: the first draw is what makes filtering possible.
    at.button[0].click().run()
    assert at.selectbox[1].options == ["Any type", "Concept", "Organization", "Person"]

    at.selectbox[1].select("Person")
    at.slider[0].set_value(50)
    at.button[0].click().run()

    assert stub.graph_calls[-1] == (None, "Person", 50)
    assert [m.value for m in at.metric] == ["1", "0", "1"]


def test_clear_conversation_appears_only_with_a_thread(stub: StubClient) -> None:
    at = open_page("app_pages/chat.py")
    assert not [b for b in at.sidebar.button if b.label == "Clear conversation"]

    at.session_state["messages"] = [
        {"role": "user", "content": "what is Chevron deference?"},
        {"role": "assistant", "content": "A rule that was overruled [1].", "citations": []},
    ]
    at.run()
    clear = [b for b in at.sidebar.button if b.label == "Clear conversation"]
    assert clear, "a thread that cannot be cleared stays on screen for the next question"

    clear[0].click().run()
    assert at.session_state["messages"] == []
