"""The citation hop: seed on the documents dense found, expand to the ones they cite.

Measured motivation, from the 13 cross-document questions: 5 needed a document NO strategy
retrieved within the top 10, and for two of them the missing document was the one every
other document cites. Nothing in dense, BM25 or the entity graph can reach it.
"""
import pytest

from models.document import RetrievedChunk
from retrieval.citation_retriever import CITATION, CitationRetriever
from fakes import FakeVectorIndex


def hit(chunk_id: str, doc_id: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, doc_id=doc_id, text=f"text of {chunk_id}",
                          filename=f"{doc_id}.pdf", page_number=1, score=score, source="vector")


class FakeCitations:
    """The CitationSearch port: (doc_id, weight, how) per related document."""

    def __init__(self, related=()):
        self.related, self.calls = list(related), []

    def related_documents(self, doc_ids, tenant_id, limit=20):
        self.calls.append((list(doc_ids), tenant_id, limit))
        return self.related[:limit]


def build(related=(), found=()):
    """(vector index, citation port, retriever) - the fakes are returned so a test can read
    their call logs without reaching through the retriever's port-typed attributes."""
    vector = FakeVectorIndex(hits=list(found))
    citations = FakeCitations(related)
    return vector, citations, CitationRetriever(vector, citations, seed_documents=2,
                                                expand_documents=3, min_score=0.0,
                                                chunks_per_document=2)


class TestSeeds:

    def test_seeds_are_distinct_documents_in_rank_order(self):
        *_, retriever = build()
        chunks = [hit("c1", "dA"), hit("c2", "dA"), hit("c3", "dB"), hit("c4", "dC")]
        # dA twice must not spend the whole budget inside one paper
        assert retriever.seeds(chunks) == ["dA", "dB"]

    def test_a_chunk_without_a_document_is_skipped(self):
        *_, retriever = build()
        orphan = hit("c1", "dA").model_copy(update={"doc_id": ""})
        assert retriever.seeds([orphan, hit("c2", "dB")]) == ["dB"]

    def test_no_chunks_means_no_seeds(self):
        *_, retriever = build()
        assert retriever.seeds([]) == []


class TestExpand:

    def test_the_second_dense_pass_is_scoped_to_the_documents_the_hop_reached(self):
        vector, citations, retriever = build(related=[("dX", 2.0, ["cites"]), ("dY", 0.5, ["co_cited"])],
                                  found=[hit("x1", "dX")])
        out = retriever.expand("why", [hit("c1", "dA")], top_k=10, tenant_id="t1")

        assert citations.calls == [(["dA"], "t1", 3)]
        # scoped to exactly the related documents, and with the expansion's own floor
        assert vector.search_calls == [("why", 10, ["dX", "dY"], "t1", 0.0)]
        assert [c.chunk_id for c in out] == ["x1"]

    def test_every_returned_chunk_is_tagged_as_a_citation_hit(self):
        _, citations, retriever = build(related=[("dX", 2.0, ["cites"])], found=[hit("x1", "dX")])
        out = retriever.expand("why", [hit("c1", "dA")], top_k=5, tenant_id="t1")
        assert [c.source for c in out] == [CITATION]

    def test_nothing_to_hop_from_does_not_touch_either_port(self):
        vector, citations, retriever = build(related=[("dX", 2.0, ["cites"])])
        assert retriever.expand("why", [], top_k=5, tenant_id="t1") == []
        assert citations.calls == [] and vector.search_calls == []

    def test_a_document_with_no_citations_returns_nothing(self):
        """Real case: all 11 court opinions have 0 CITES edges, so the legal half hops nowhere."""
        vector, citations, retriever = build(related=[], found=[hit("x1", "dX")])
        assert retriever.expand("why", [hit("c1", "dA")], top_k=5, tenant_id="t1") == []
        assert vector.search_calls == []  # no second pass when there is nowhere to look


class TestCoverage:
    """The list is for coverage, not depth: dense already supplies depth, and the one thing it
    cannot do is reach a document the query does not describe. Measured on x13, where the hop
    reached hipporag2.pdf and then returned 1 chunk of it against 22 of graphrag-bench.pdf, so
    the chunk it existed to surface sat below rank 10 and never reached fusion."""

    def test_each_reached_document_appears_before_any_document_repeats(self):
        found = [hit("b1", "dB", 0.9), hit("b2", "dB", 0.8), hit("b3", "dB", 0.7),
                 hit("c1", "dC", 0.4)]
        _, _, retriever = build(related=[("dB", 2.0, ["cites"]), ("dC", 0.5, ["co_cited"])],
                                found=found)
        out = retriever.expand("why", [hit("a1", "dA")], top_k=10, tenant_id="t1")
        # dC's only chunk is the weakest of the four and still reaches rank 2
        assert [c.chunk_id for c in out] == ["b1", "c1", "b2"]

    def test_the_cap_applies_per_document_not_to_the_list(self):
        found = [hit(f"b{i}", "dB", 0.9 - i / 10) for i in range(4)] + \
                [hit(f"c{i}", "dC", 0.5 - i / 10) for i in range(4)]
        _, _, retriever = build(related=[("dB", 2.0, ["cites"]), ("dC", 0.5, ["co_cited"])],
                                found=found)
        out = retriever.expand("why", [hit("a1", "dA")], top_k=10, tenant_id="t1")
        assert [c.chunk_id for c in out] == ["b0", "c0", "b1", "c1"]  # 2 each, interleaved

    def test_a_document_with_fewer_chunks_than_the_cap_is_not_padded(self):
        _, _, retriever = build(related=[("dB", 2.0, ["cites"])],
                                found=[hit("b1", "dB", 0.9)])
        out = retriever.expand("why", [hit("a1", "dA")], top_k=10, tenant_id="t1")
        assert [c.chunk_id for c in out] == ["b1"]


class TestRequestScope:

    def test_the_requests_own_document_filter_still_wins(self):
        """A question scoped to one document must not be answered out of another."""
        vector, citations, retriever = build(related=[("dX", 2.0, ["cites"]), ("dY", 0.5, ["co_cited"])],
                                  found=[hit("y1", "dY")])
        retriever.expand("why", [hit("c1", "dA")], top_k=5, tenant_id="t1", doc_ids=["dY", "dZ"])
        assert vector.search_calls == [("why", 5, ["dY"], "t1", 0.0)]

    def test_a_filter_that_excludes_the_whole_hop_returns_nothing(self):
        vector, citations, retriever = build(related=[("dX", 2.0, ["cites"])], found=[hit("x1", "dX")])
        out = retriever.expand("why", [hit("c1", "dA")], top_k=5, tenant_id="t1", doc_ids=["dQ"])
        assert out == [] and vector.search_calls == []


@pytest.mark.asyncio
async def test_fusion_surfaces_a_chunk_only_the_citation_hop_found():
    """The point of the whole thing: a passage no other list holds reaches the top k."""
    from retrieval.hybrid_retriever import HybridRetriever
    from retrieval.reranker import PassThroughReranker
    from fakes import FakeGraphSearch

    dense = [hit("c1", "dA", 0.9)]
    citation = [hit("x1", "dX", 0.4).model_copy(update={"source": CITATION})]
    vector = FakeVectorIndex()
    retriever = HybridRetriever(vector, FakeGraphSearch(), PassThroughReranker(), rrf_k=60)

    fused = await retriever.fuse("why", dense, [], [], top_k=5, citation=citation)

    assert [c.chunk_id for c in fused.chunks] == ["c1", "x1"]
    assert fused.breakdown == {"vector": 1, "keyword": 0, "graph": 0, CITATION: 1}
