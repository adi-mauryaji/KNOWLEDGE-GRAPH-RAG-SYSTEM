"""Retrieval through citations: the hop that reaches a document the query does not describe.

Measured on the 13 cross-document questions of `golden_set_corpus.json`, 5 needed a document
that NO strategy retrieved within the top 10, and in two of those the missing document was
the one every other document cites. Dense search cannot find it, because the question is
phrased in the citing document's terms; BM25 cannot, because the words are not there; and the
entity graph cannot, because D4 measured 0 of 692 entity relationships joining two documents.
A citation can, and it is ground truth rather than inference (ADR-017).

The hop is deliberately two-stage, seeded by the retrieval that already works:

    query -> dense hits -> the documents they came from -> documents those cite, are cited by,
    or co-cite -> search AGAIN, scoped to just those documents

The second pass is what ranks the expanded chunks, so a citation link decides which documents
are candidates and relevance decides which passage. It runs with its own floor (`min_score`,
default 0.0) because the entire point is passages that did not clear the global bar: if they
had, this retriever would be unnecessary. `scoped_keyword` makes that pass dense + BM25 fused
rather than dense alone, which is where most of its recall comes from (`_scoped`).

Scope, measured and not promised away: of the 13 cross-document questions, 8 have their
document pair connected in the live citation graph and 5 do not, and those 5 are exactly the
legal ones. All 11 court opinions carry 0 citation edges, because their references are
reporter cites ("467 U. S. 837") which the extractor does not read, and because only 3 of
the 11 print their own citation anywhere in their text - three are slip opinions whose
citation is literally "603 U. S. ____". So this retriever cannot reach the Chevron line of
cases at all, and no weighting of it will change that. The manifest's declared citations
would close the gap and must not be used for it: they are the benchmark's answer key.
"""
from __future__ import annotations

from core.ports import CitationSearch, VectorIndex
from models.document import RetrievedChunk
from retrieval.fusion import reciprocal_rank_fusion

CITATION = "citation"


class CitationRetriever:
    """One ranked list of chunks, from documents the seed documents are cited-connected to."""

    def __init__(self, vector_index: VectorIndex, citations: CitationSearch,
                 seed_documents: int = 3, expand_documents: int = 5, min_score: float = 0.0,
                 chunks_per_document: int = 2, scoped_keyword: bool = False, rrf_k: int = 60,
                 max_hops: int = 1):
        self.vector_index = vector_index
        self.citations = citations
        self.seed_documents = seed_documents
        self.expand_documents = expand_documents
        self.min_score = min_score
        self.chunks_per_document = chunks_per_document
        self.scoped_keyword = scoped_keyword
        self.rrf_k = rrf_k
        self.max_hops = max_hops

    def seeds(self, chunks: list[RetrievedChunk]) -> list[str]:
        """The first `seed_documents` distinct documents in the ranking, best first.

        Distinct documents rather than first N chunks: a dense list is often several chunks
        of one paper, and seeding on chunks would spend the whole budget inside it.
        """
        out: list[str] = []
        for chunk in chunks:
            if chunk.doc_id and chunk.doc_id not in out:
                out.append(chunk.doc_id)
                if len(out) == self.seed_documents:
                    break
        return out

    def expand(self, query: str, seed_chunks: list[RetrievedChunk], top_k: int,
               tenant_id: str, doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        """Chunks from the cited-connected documents, most query-relevant first.

        `doc_ids` is the request's own document filter: a question scoped to one document must
        not be answered out of another, so the expansion is intersected with it and returns
        nothing when the filter excludes everything the citations reached.
        """
        seed_ids = self.seeds(seed_chunks)
        if not seed_ids:
            return []
        related = self.citations.related_documents(seed_ids, tenant_id,
                                                   limit=self.expand_documents,
                                                   max_hops=self.max_hops)
        targets = [doc_id for doc_id, _, _ in related]
        if doc_ids is not None:
            allowed = set(doc_ids)
            targets = [doc_id for doc_id in targets if doc_id in allowed]
        if not targets:
            return []
        hits = self._scoped(query, targets, top_k, tenant_id)
        return [chunk.model_copy(update={"source": CITATION})
                for chunk in self._by_document(hits)]

    def _scoped(self, query: str, targets: list[str], top_k: int,
                tenant_id: str) -> list[RetrievedChunk]:
        """The reached documents' chunks, most query-relevant first.

        Dense alone was the first version and it is the weaker half. Measured 2026-12-09 on the
        13 cross-document questions: the hop reaches a document that holds an expected passage
        in 7 of them, and the scoped DENSE pass then surfaces that passage in 1. Scoped BM25
        surfaces 2, and an RRF of the two surfaces 3 - x01's passage moves from rank 9 to
        rank 1, and x12's and x13's appear at all. The reason is the same one that makes this
        retriever exist: the question is phrased in the citing document's words, so the cited
        document's passage is a poor dense match by construction, while a reporter cite or a
        model name in it is an exact lexical hit. BM25 is also the strongest single strategy on
        this golden set globally (recall@10 0.21 against dense's 0.07).

        `min_score` floors the dense half only; BM25 has no comparable scale and needs none,
        because the document set is already restricted to what a citation edge reached.
        """
        dense = self.vector_index.search(query, top_k, targets, tenant_id, self.min_score)
        if not self.scoped_keyword:
            return dense
        keyword = self.vector_index.keyword_search(query, top_k, targets, tenant_id)
        fused = reciprocal_rank_fusion({"vector": [c.chunk_id for c in dense],
                                        "keyword": [c.chunk_id for c in keyword]}, k=self.rrf_k)
        known = {c.chunk_id: c for c in dense + keyword}
        return [known[chunk_id] for chunk_id, _, _ in fused]

    def _by_document(self, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Each reached document's best chunk first, then its second, and so on.

        This list exists for COVERAGE, not depth: dense already supplies depth, and the one
        thing it cannot do is reach a document the query does not describe. Left in plain
        relevance order the expansion fails at its own job - measured on x13, where the hop
        did reach hipporag2.pdf and then returned 1 chunk of it against 22 of
        graphrag-bench.pdf, so the chunk it existed to surface sat below rank 10 and never
        reached fusion. Round-robin puts every reached document inside the first few ranks.
        """
        per_document: dict[str, list[RetrievedChunk]] = {}
        for chunk in hits:                      # already best-first within each document
            per_document.setdefault(chunk.doc_id, []).append(chunk)
        out: list[RetrievedChunk] = []
        for rank in range(self.chunks_per_document):
            for chunks in per_document.values():  # insertion order = best document first
                if rank < len(chunks):
                    out.append(chunks[rank])
        return out
