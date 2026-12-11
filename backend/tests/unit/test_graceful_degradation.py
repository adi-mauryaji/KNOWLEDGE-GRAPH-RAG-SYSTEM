"""One retriever down must not take the whole answer with it - and must not pass silently.

The handbook names this as a known gap (section 21.2 Q34, 21.7): `retrieve` gathers dense,
BM25 and the graph without `return_exceptions=True`, so Neo4j being unreachable fails a query
that Qdrant could already answer. Confirmed in the code before these were written.

Two decisions are encoded here, and the second is the one worth arguing about:

1. **At least one retriever succeeded → degrade.** Use what came back.
2. **Every retriever failed → RAISE.** "The corpus has nothing" and "retrieval is broken" must
   not look the same to the caller. `ChatService` answers a no-chunk retrieval with its fixed
   NO_ANSWER and no LLM call, so swallowing a total outage would hand the user a confident
   "no information found" while the stack is down. An exception is the honest signal.

And degradation has to be VISIBLE or it is just a slower outage: a failed retriever that
reports 0 chunks is indistinguishable from one that found nothing, which is how a dead Neo4j
survives for weeks. So `Retrieval.degraded` names what was lost, and a warning is logged.
"""
from __future__ import annotations

import logging

import pytest
from fakes import FakeGraphSearch, FakeVectorIndex, chunk

from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import PassThroughReranker


class Broken:
    """A retriever whose every call fails, the way an unreachable service does."""

    def __init__(self, label: str):
        self.label = label

    def __call__(self, *args, **kwargs):
        raise ConnectionError(f"{self.label} unreachable")


def build(dense_hits=(), keyword_hits=(), graph_hits=(), *, break_dense=False,
          break_keyword=False, break_graph=False) -> HybridRetriever:
    vector = FakeVectorIndex(hits=list(dense_hits), keyword_hits=list(keyword_hits),
                             by_id={c.chunk_id: c for c in dense_hits})
    graph = FakeGraphSearch(hits=list(graph_hits))
    if break_dense:
        vector.search = Broken("qdrant dense")      # type: ignore[method-assign]
    if break_keyword:
        vector.keyword_search = Broken("qdrant bm25")  # type: ignore[method-assign]
    if break_graph:
        graph.search = Broken("neo4j")              # type: ignore[method-assign]
    return HybridRetriever(vector, graph, PassThroughReranker(), rrf_k=60)


@pytest.mark.asyncio
async def test_the_graph_being_down_does_not_fail_a_query_qdrant_can_answer():
    """The handbook's Q34, as a test: this is the gap that prompted the whole file."""
    retriever = build(dense_hits=[chunk("c1", 0.9)], break_graph=True)

    result = await retriever.retrieve("why", top_k=5, doc_ids=None, tenant_id="t")

    assert [c.chunk_id for c in result.chunks] == ["c1"]
    assert result.degraded == ["graph"], "and it says which retriever was lost"


@pytest.mark.asyncio
async def test_bm25_being_down_leaves_dense_and_the_graph():
    retriever = build(dense_hits=[chunk("c1", 0.9)], break_keyword=True)

    result = await retriever.retrieve("why", top_k=5, doc_ids=None, tenant_id="t")

    assert [c.chunk_id for c in result.chunks] == ["c1"]
    assert result.degraded == ["keyword"]


@pytest.mark.asyncio
async def test_dense_being_down_still_answers_from_bm25():
    """Dense is the primary list and the citation expansion's seed, so losing it costs the
    most - which is exactly why it must not cost everything."""
    retriever = build(keyword_hits=[chunk("k1", 0.5)], break_dense=True)

    result = await retriever.retrieve("why", top_k=5, doc_ids=None, tenant_id="t")

    assert [c.chunk_id for c in result.chunks] == ["k1"]
    assert result.degraded == ["vector"]


@pytest.mark.asyncio
async def test_every_retriever_down_raises_rather_than_reporting_an_empty_corpus():
    """The decision this file exists to pin. A total outage that returns no chunks would be
    answered with ChatService's fixed NO_ANSWER - a confident "nothing found" over a dead
    stack. Raising is the only honest outcome."""
    retriever = build(break_dense=True, break_keyword=True, break_graph=True)

    with pytest.raises(ConnectionError):
        await retriever.retrieve("why", top_k=5, doc_ids=None, tenant_id="t")


@pytest.mark.asyncio
async def test_a_degraded_retrieval_is_logged_as_a_warning_naming_the_retriever(caplog):
    """Visible or it is just a slower outage: a failed retriever reporting 0 chunks reads
    exactly like one that found nothing."""
    retriever = build(dense_hits=[chunk("c1", 0.9)], break_graph=True)

    with caplog.at_level(logging.WARNING):
        await retriever.retrieve("why", top_k=5, doc_ids=None, tenant_id="t")

    assert any("graph" in r.message and "neo4j unreachable" in r.message
               for r in caplog.records), caplog.text


@pytest.mark.asyncio
async def test_a_healthy_retrieval_reports_nothing_degraded():
    """No false alarms: `degraded` is empty when every retriever answered."""
    retriever = build(dense_hits=[chunk("c1", 0.9)], keyword_hits=[chunk("k1", 0.5)])

    result = await retriever.retrieve("why", top_k=5, doc_ids=None, tenant_id="t")

    assert result.degraded == []


@pytest.mark.asyncio
async def test_dense_down_and_the_graph_up_does_not_fail_on_hydrating_the_graphs_chunks():
    """The hole the first version of this fix left open, which is why it has a test.

    A graph hit carries only a chunk id, so `fuse` hydrates its text from Qdrant. If Qdrant's
    dense search is what went down, that hydration call goes to the same dead service - and
    the degradation above would have rescued the query only to fail one line later. The
    unhydrated chunk has no text and cannot be shown, so it is dropped; what the graph added
    is lost, which is what `degraded` is for saying.
    """
    vector = FakeVectorIndex(keyword_hits=[chunk("k1", 0.5)])
    vector.search = Broken("qdrant dense")          # type: ignore[method-assign]
    vector.fetch_by_ids = Broken("qdrant hydrate")  # type: ignore[method-assign]
    retriever = HybridRetriever(vector, FakeGraphSearch(hits=[("g1", 0.8)]),
                                PassThroughReranker(), rrf_k=60)

    result = await retriever.retrieve("why", top_k=5, doc_ids=None, tenant_id="t")

    assert [c.chunk_id for c in result.chunks] == ["k1"], "BM25's answer survives both failures"
    assert result.degraded == ["vector", "hydration"]
