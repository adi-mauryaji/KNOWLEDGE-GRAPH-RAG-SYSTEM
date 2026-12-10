"""One ranked list of chunks per retrieval strategy, so each can be scored on its own.

dense, BM25 and graph come straight from the ports at the same pool depth fusion sees; every
`fused(k=…)` row then re-fuses those three lists through the production HybridRetriever, so a
whole RRF k sweep costs one query pass and no fusion logic is duplicated here.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import perf_counter

from core.ports import CitationExpansion, GraphSearch, Reranker, VectorIndex
from evaluation.golden_set import GoldenQuestion
from models.document import RetrievedChunk
from retrieval.citation_retriever import CITATION
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import PassThroughReranker

VECTOR, KEYWORD, GRAPH = "vector", "keyword", "graph"


@dataclass(frozen=True)
class Knobs:
    """What a run is measuring. Defaults mirror the application's settings."""
    cutoffs: tuple[int, ...] = (1, 3, 5)
    min_score: float = 0.5          # dense score threshold (MIN_RELEVANCE_SCORE)
    rrf_ks: tuple[int, ...] = (60,)  # one fused row per value (RRF_K)
    graph_weights: tuple[float, ...] = (1.0,)  # RRF weight on the graph list; a fused row per value
    citation_weights: tuple[float, ...] = (1.0,)  # RRF weight on the citation list, same shape
    use_graph: bool = True
    use_citations: bool = True       # score the citation expansion, and include it in the fused rows
    # Resolved citations followed from a seed document. Recorded here so a run's JSON says
    # which depth produced it: 1 is the application default, and 2 is the depth the live
    # corpus has 81 extra document pairs at.
    citation_hops: int = 1
    rerank: bool = True              # also score the configured Reranker on top of the first fused row
    # How deep each retriever goes. None means the production rule, `pool_size(max_k)` = 40 at
    # k=10. Overridable because depth turned out to decide what is reachable at all: every one
    # of the 28 real expectations is in dense or BM25 somewhere, but only 17 within 40 - 20
    # within 80, 23 within 160 and all 28 within 320 (ADR-021). A deeper pool costs
    # milliseconds in search and nothing in the reranker, which reads `top_n` whatever the
    # pool holds.
    pool_depth: int | None = None

    @property
    def max_k(self) -> int:
        return max(self.cutoffs)

    @property
    def pool(self) -> int:
        return self.pool_depth or HybridRetriever.pool_size(self.max_k)


@dataclass(frozen=True)
class Ranking:
    """What one strategy returned for one question, best first."""
    strategy: str
    chunks: list[RetrievedChunk]
    elapsed_ms: float


def fused_name(rrf_k: int, graph_weight: float = 1.0, citations: bool = False,
               citation_weight: float = 1.0) -> str:
    """Plain RRF keeps the short name, so a weighted row is visibly a different thing."""
    name = f"fused(k={rrf_k})" if graph_weight == 1.0 else f"fused(k={rrf_k}, graph={graph_weight:g})"
    if not citations:
        return name
    return f"{name}+cite" if citation_weight == 1.0 else f"{name}+cite({citation_weight:g})"


def _elapsed_ms(since: float) -> float:
    return (perf_counter() - since) * 1000


async def retrieve_all(vector_index: VectorIndex, graph_search: GraphSearch, reranker: Reranker,
                       question: GoldenQuestion, tenant_id: str, knobs: Knobs,
                       citations: CitationExpansion | None = None) -> list[Ranking]:
    """Every strategy's ranking for one question. The three retrievers are timed one at a time,
    so each row's ms is that retriever's own cost; the API runs them concurrently."""
    query, doc_ids, pool = question.question, question.doc_ids, knobs.pool

    started = perf_counter()
    dense = await asyncio.to_thread(vector_index.search, query, pool, doc_ids, tenant_id, knobs.min_score)
    rankings = [Ranking(VECTOR, dense, _elapsed_ms(started))]

    started = perf_counter()
    keyword = await asyncio.to_thread(vector_index.keyword_search, query, pool, doc_ids, tenant_id)
    rankings.append(Ranking(KEYWORD, keyword, _elapsed_ms(started)))

    graph_hits: list[tuple[str, float]] = []
    if knobs.use_graph:
        started = perf_counter()
        graph_hits = await asyncio.to_thread(graph_search.search, query, pool, doc_ids, tenant_id)
        graph_chunks = await _hydrate(vector_index, graph_hits)
        rankings.append(Ranking(GRAPH, graph_chunks, _elapsed_ms(started)))

    # The citation list is seeded by the dense ranking, so it is a second stage rather than a
    # fourth concurrent retriever; its ms is the hop plus its own scoped dense pass.
    expanding = citations is not None and knobs.use_citations
    citation_chunks: list[RetrievedChunk] = []
    if expanding:
        assert citations is not None
        started = perf_counter()
        citation_chunks = await asyncio.to_thread(citations.expand, query, dense, pool,
                                                  tenant_id, doc_ids)
        rankings.append(Ranking(CITATION, citation_chunks, _elapsed_ms(started)))

    for rrf_k in knobs.rrf_ks:
        for graph_weight in knobs.graph_weights:
            fuser = HybridRetriever(vector_index, graph_search, _FUSION_ONLY, min_score=knobs.min_score,
                                    rrf_k=rrf_k, weights={"graph": graph_weight})
            started = perf_counter()
            fused = await fuser.fuse(query, dense, keyword, graph_hits, knobs.max_k)
            rankings.append(Ranking(fused_name(rrf_k, graph_weight), fused.chunks, _elapsed_ms(started)))
            if not expanding:
                continue
            # The same fusion with the citation list added, so each row pair isolates its
            # effect. Emitted whenever the expansion is CONFIGURED, even for a question it
            # found nothing for: a row name that depended on per-question data split one
            # strategy across two names, and each then averaged over its own subset of
            # questions, which made the pair look comparable when it was not.
            for citation_weight in knobs.citation_weights:
                cite_fuser = HybridRetriever(vector_index, graph_search, _FUSION_ONLY,
                                             min_score=knobs.min_score, rrf_k=rrf_k,
                                             weights={"graph": graph_weight,
                                                      CITATION: citation_weight})
                started = perf_counter()
                with_cites = await cite_fuser.fuse(query, dense, keyword, graph_hits,
                                                   knobs.max_k, citation_chunks)
                rankings.append(Ranking(
                    fused_name(rrf_k, graph_weight, True, citation_weight),
                    with_cites.chunks, _elapsed_ms(started)))

    if knobs.rerank:
        rrf_k, graph_weight = knobs.rrf_ks[0], knobs.graph_weights[0]
        citation_weight = knobs.citation_weights[0]
        fuser = HybridRetriever(vector_index, graph_search, reranker, min_score=knobs.min_score,
                                rrf_k=rrf_k, weights={"graph": graph_weight,
                                                      CITATION: citation_weight})
        started = perf_counter()
        reranked = await fuser.fuse(query, dense, keyword, graph_hits, knobs.max_k, citation_chunks)
        # named from the configuration, never from what this question happened to return
        rankings.append(Ranking(
            f"{fused_name(rrf_k, graph_weight, expanding, citation_weight)}+rerank",
            reranked.chunks, _elapsed_ms(started)))

    return rankings


async def _hydrate(vector_index: VectorIndex, hits: list[tuple[str, float]]) -> list[RetrievedChunk]:
    """Chunk text for the graph's ids, kept in the graph's own order (fetch_by_ids promises none);
    ids no longer in Qdrant drop out, as they do in production."""
    if not hits:
        return []
    found = {c.chunk_id: c for c in await asyncio.to_thread(vector_index.fetch_by_ids, [cid for cid, _ in hits])}
    return [found[cid].model_copy(update={"score": score}) for cid, score in hits if cid in found]


# `fused(k=…)` rows are fusion on its own, whatever Reranker the application is configured with
_FUSION_ONLY = PassThroughReranker()
