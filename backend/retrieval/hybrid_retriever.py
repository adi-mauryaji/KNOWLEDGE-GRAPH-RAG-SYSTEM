import asyncio
from dataclasses import dataclass, field

from core.ports import GraphSearch, Reranker, VectorIndex
from models.document import RetrievedChunk
from retrieval.citation_retriever import CITATION, CitationRetriever
from retrieval.context_builder import ContextBuilder
from retrieval.fusion import reciprocal_rank_fusion


@dataclass
class Retrieval:
    context: str
    chunks: list[RetrievedChunk]
    breakdown: dict[str, int] = field(default_factory=dict)  # retriever -> chunks it found among `chunks`


class HybridRetriever:
    """dense ∥ BM25 ∥ graph → citation expansion → weighted RRF → reranker → top_k → context
    (ADR-003 decision 8). The citation list is a second stage, not a fourth concurrent
    retriever: it is seeded by the dense hits, because it needs a document to hop from."""

    def __init__(self, vector_index: VectorIndex, graph_search: GraphSearch, reranker: Reranker,
                 context_builder: ContextBuilder | None = None, min_score: float = 0.5, rrf_k: int = 60,
                 weights: dict[str, float] | None = None,
                 citation_retriever: CitationRetriever | None = None):
        self.vector_index = vector_index
        self.graph_search = graph_search
        self.reranker = reranker
        self.context_builder = context_builder or ContextBuilder()
        self.min_score = min_score
        self.rrf_k = rrf_k
        self.weights = weights  # retriever name -> RRF weight; None = 1.0 each (plain RRF)
        self.citation_retriever = citation_retriever  # None: no citation expansion

    @staticmethod
    def pool_size(top_k: int) -> int:
        """Each retriever goes deeper than top_k so fusion has candidates to work with."""
        return max(top_k * 4, 20)

    async def retrieve(self, query: str, top_k: int, doc_ids: list[str] | None, tenant_id: str,
                       use_graph: bool = True) -> Retrieval:
        pool = self.pool_size(top_k)

        async def graph_hits() -> list[tuple[str, float]]:
            if not use_graph:
                return []
            return await asyncio.to_thread(self.graph_search.search, query, pool, doc_ids, tenant_id)

        dense, keyword, graph = await asyncio.gather(
            asyncio.to_thread(self.vector_index.search, query, pool, doc_ids, tenant_id, self.min_score),
            asyncio.to_thread(self.vector_index.keyword_search, query, pool, doc_ids, tenant_id),
            graph_hits(),
        )
        citation: list[RetrievedChunk] = []
        if self.citation_retriever is not None:
            citation = await asyncio.to_thread(self.citation_retriever.expand, query, dense,
                                               pool, tenant_id, doc_ids)
        return await self.fuse(query, dense, keyword, graph, top_k, citation)

    async def fuse(self, query: str, dense: list[RetrievedChunk], keyword: list[RetrievedChunk],
                   graph: list[tuple[str, float]], top_k: int,
                   citation: list[RetrievedChunk] | None = None) -> Retrieval:
        """Fusion onwards, on lists already retrieved: the eval harness scores RRF k and the
        reranker by calling this with one query pass (evaluation/strategies.py)."""
        citation = citation or []
        fused = reciprocal_rank_fusion({
            "vector": [c.chunk_id for c in dense],
            "keyword": [c.chunk_id for c in keyword],
            "graph": [chunk_id for chunk_id, _ in graph],
            CITATION: [c.chunk_id for c in citation],
        }, k=self.rrf_k, weights=self.weights)

        known = {c.chunk_id: c for c in dense + keyword + citation}
        missing = [chunk_id for chunk_id, _, _ in fused if chunk_id not in known]
        if missing:  # graph-only hits: fetch their text
            known.update({c.chunk_id: c for c in await asyncio.to_thread(self.vector_index.fetch_by_ids, missing)})

        found_by: dict[str, set[str]] = {}
        candidates = []
        for chunk_id, score, sources in fused:
            chunk = known.get(chunk_id)
            if chunk is None:  # in the graph but no longer in Qdrant
                continue
            found_by[chunk_id] = sources
            source = next(iter(sources)) if len(sources) == 1 else "hybrid"
            candidates.append(chunk.model_copy(update={"score": score, "source": source}))

        top = self.reranker.rerank(candidates, query)[:top_k]
        # citation only appears when the expansion is configured: an always-zero key would
        # read as "the hop found nothing" on every deployment that has not turned it on
        names = ["vector", "keyword", "graph"]
        if citation or self.citation_retriever is not None:
            names.append(CITATION)
        breakdown = {name: sum(1 for c in top if name in found_by[c.chunk_id]) for name in names}
        return Retrieval(context=self.context_builder.build(top, query), chunks=top, breakdown=breakdown)
