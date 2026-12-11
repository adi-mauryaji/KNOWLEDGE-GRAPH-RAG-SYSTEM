import asyncio

from core.ports import GraphSearch, Reranker, Retrieval, Telemetry, VectorIndex
from core.telemetry import NullTelemetry
from models.document import RetrievedChunk
from retrieval.citation_retriever import CITATION, CitationRetriever
from retrieval.context_builder import ContextBuilder
from retrieval.fusion import reciprocal_rank_fusion
from utils.logger import get_logger

logger = get_logger(__name__)


class HybridRetriever:
    """dense ∥ BM25 ∥ graph → citation expansion → weighted RRF → reranker → top_k → context
    (ADR-003 decision 8). The citation list is a second stage, not a fourth concurrent
    retriever: it is seeded by the dense hits, because it needs a document to hop from."""

    def __init__(self, vector_index: VectorIndex, graph_search: GraphSearch, reranker: Reranker,
                 context_builder: ContextBuilder | None = None, min_score: float = 0.5, rrf_k: int = 60,
                 weights: dict[str, float] | None = None,
                 citation_retriever: CitationRetriever | None = None,
                 telemetry: Telemetry | None = None):
        self.vector_index = vector_index
        self.graph_search = graph_search
        self.reranker = reranker
        self.context_builder = context_builder or ContextBuilder()
        self.min_score = min_score
        self.rrf_k = rrf_k
        self.weights = weights  # retriever name -> RRF weight; None = 1.0 each (plain RRF)
        self.citation_retriever = citation_retriever  # None: no citation expansion
        self.telemetry = telemetry or NullTelemetry()

    @staticmethod
    def pool_size(top_k: int) -> int:
        """Each retriever goes deeper than top_k so fusion has candidates to work with."""
        return max(top_k * 4, 20)

    async def retrieve(self, query: str, top_k: int, doc_ids: list[str] | None, tenant_id: str,
                       use_graph: bool = True) -> Retrieval:
        pool = self.pool_size(top_k)

        # Each stage is its own coroutine so `gather` gives it a task, and a task gets its own
        # copy of the context: concurrent stages time themselves without sharing a span.
        async def dense_hits() -> list[RetrievedChunk]:
            with self.telemetry.span("dense", pool=pool) as span:
                hits = await asyncio.to_thread(self.vector_index.search, query, pool, doc_ids,
                                               tenant_id, self.min_score)
                span.set(found=len(hits))
                return hits

        async def keyword_hits() -> list[RetrievedChunk]:
            with self.telemetry.span("keyword", pool=pool) as span:
                hits = await asyncio.to_thread(self.vector_index.keyword_search, query, pool,
                                               doc_ids, tenant_id)
                span.set(found=len(hits))
                return hits

        async def graph_hits() -> list[tuple[str, float]]:
            if not use_graph:
                return []
            with self.telemetry.span("graph", pool=pool) as span:
                hits = await asyncio.to_thread(self.graph_search.search, query, pool, doc_ids,
                                               tenant_id)
                span.set(found=len(hits))
                return hits

        with self.telemetry.span("retrieve", top_k=top_k, graph=use_graph) as whole:
            # One unreachable service must not fail a query the others can answer, and must
            # not pass unnoticed either. `graph_hits` returns [] without a call when
            # `use_graph` is off, so anything in `failures` is a real outage.
            attempted = 2 + (1 if use_graph else 0)
            outcomes = await asyncio.gather(dense_hits(), keyword_hits(), graph_hits(),
                                            return_exceptions=True)
            degraded: list[str] = []
            failures: list[BaseException] = []
            lists: list = []
            for name, outcome in zip(("vector", "keyword", "graph"), outcomes):
                if isinstance(outcome, BaseException):
                    logger.warning(f"{name} retrieval failed, degrading without it: {outcome}")
                    degraded.append(name)
                    failures.append(outcome)
                    lists.append([])
                else:
                    lists.append(outcome)
            if len(failures) == attempted:
                # Every retriever asked is down. Returning no chunks would be answered with
                # ChatService's fixed NO_ANSWER - a confident "nothing found" over a dead
                # stack - so the caller has to see the outage instead.
                logger.error("every retriever failed; not reporting an empty corpus")
                raise failures[0]
            dense, keyword, graph = lists

            citation: list[RetrievedChunk] = []
            if self.citation_retriever is not None:
                with self.telemetry.span("citation", pool=pool) as span:
                    try:
                        citation = await asyncio.to_thread(self.citation_retriever.expand,
                                                           query, dense, pool, tenant_id,
                                                           doc_ids)
                    except Exception as e:  # the expansion reads Neo4j, same exposure
                        logger.warning(f"citation expansion failed, degrading without it: {e}")
                        degraded.append(CITATION)
                    span.set(found=len(citation))
            result = await self.fuse(query, dense, keyword, graph, top_k, citation, degraded)
            whole.set(**result.breakdown)
            if result.degraded:
                whole.set(degraded=",".join(result.degraded))
            return result

    async def fuse(self, query: str, dense: list[RetrievedChunk], keyword: list[RetrievedChunk],
                   graph: list[tuple[str, float]], top_k: int,
                   citation: list[RetrievedChunk] | None = None,
                   degraded: list[str] | None = None) -> Retrieval:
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
            try:
                known.update({c.chunk_id: c for c in
                              await asyncio.to_thread(self.vector_index.fetch_by_ids, missing)})
            except Exception as e:
                # Hydration reads Qdrant, so "dense down, graph up" lands here - and without
                # this the degradation above would still fail the query it just rescued. An
                # unhydrated chunk has no text and is dropped below either way.
                logger.warning(f"hydrating {len(missing)} graph-only chunk(s) failed: {e}")
                degraded = [*(degraded or []), "hydration"]

        found_by: dict[str, set[str]] = {}
        candidates = []
        for chunk_id, score, sources in fused:
            chunk = known.get(chunk_id)
            if chunk is None:  # in the graph but no longer in Qdrant
                continue
            found_by[chunk_id] = sources
            source = next(iter(sources)) if len(sources) == 1 else "hybrid"
            candidates.append(chunk.model_copy(update={"score": score, "source": source}))

        with self.telemetry.span("rerank", candidates=len(candidates)) as span:
            top = self.reranker.rerank(candidates, query)[:top_k]
            span.set(kept=len(top))
        # citation only appears when the expansion is configured: an always-zero key would
        # read as "the hop found nothing" on every deployment that has not turned it on
        names = ["vector", "keyword", "graph"]
        if citation or self.citation_retriever is not None:
            names.append(CITATION)
        breakdown = {name: sum(1 for c in top if name in found_by[c.chunk_id]) for name in names}
        built = self.context_builder.build(top)
        if built.dropped:
            # Worth a line of its own: these chunks were retrieved, ranked, and still never
            # shown to the model, and before this nothing anywhere said so.
            with self.telemetry.span("context", kept=len(built.chunks), dropped=built.dropped,
                                     est_tokens=built.estimated_tokens):
                pass
        return Retrieval(context=built.text, chunks=top, breakdown=breakdown,
                         context_chunks=built.chunks, degraded=list(degraded or []))
