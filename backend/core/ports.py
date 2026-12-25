"""Ports: the interfaces services depend on (ADR-003).

Adapters stay in llm/, embeddings/, ingestion/, graph/, vector_store/ and
retrieval/; bootstrap.py picks them from the settings and builds them once.
A new provider is a new adapter that satisfies one of these protocols.
"""
from __future__ import annotations

from contextlib import AbstractAsyncContextManager, AbstractContextManager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, AsyncIterator, Protocol

if TYPE_CHECKING:
    from core.api_keys import ApiKeyInfo
    from llama_index.core import Document
    from models.document import Chunk, DocumentMetadata, JobInfo, RetrievedChunk
    from models.graph import Entity, ExtractionResult, Relationship

# Ingestion stages in pipeline order; each has a status row per document
INGESTION_STAGES = ("parse", "chunk", "embed", "extract")


class DocumentRepository(Protocol):
    """System of record for documents, their chunks and ingestion stages (ADR-003)."""

    async def add(self, meta: DocumentMetadata, tenant_id: str) -> None: ...

    async def get(self, doc_id: str, tenant_id: str) -> DocumentMetadata | None: ...

    async def list_for_tenant(self, tenant_id: str) -> list[DocumentMetadata]: ...

    async def find_by_hash(self, file_hash: str, tenant_id: str) -> DocumentMetadata | None:
        """This tenant's document with these exact bytes, if it holds one (ADR-044).

        Scoped by tenant, and that is the whole safety of it: a cross-tenant match would
        tell one client that another client holds a file, and would hand it their doc_id.
        An empty hash never matches - rows written before the hash was recorded carry one.
        """
        ...

    async def update(self, meta: DocumentMetadata, tenant_id: str) -> None: ...

    async def delete(self, doc_id: str, tenant_id: str) -> bool: ...

    async def replace_chunks(self, doc_id: str, chunks: list[Chunk], tenant_id: str) -> None: ...

    async def list_chunks(self, doc_id: str, tenant_id: str) -> list[Chunk]: ...

    async def set_stage(self, doc_id: str, stage: str, status: str, error: str | None = None) -> None: ...

    async def get_stages(self, doc_id: str) -> dict[str, tuple[str, str | None]]: ...


class JobQueue(Protocol):
    """Background jobs (ADR-003): uploads return at once, a worker runs the pipeline."""

    async def enqueue_ingestion(self, doc_id: str, tenant_id: str) -> int: ...

    async def latest_job(self, doc_id: str) -> JobInfo | None: ...


class ApiKeyStore(Protocol):
    """Resolves a presented API key to the tenant it belongs to (ADR-041).

    `tenant_for_key` is the only member on the request path, and it is the only thing the
    HTTP seam is allowed to ask: a store that answered "is this key valid" separately from
    "whose is it" would let a caller authenticate as one tenant and read another's.
    """

    async def tenant_for_key(self, key: str) -> str | None: ...

    async def create(self, tenant_id: str, label: str = "") -> str:
        """Mints a key, stores its hash and returns the key - the only time it exists."""
        ...

    async def revoke(self, prefix: str) -> bool: ...

    async def list_keys(self, tenant_id: str | None = None) -> list[ApiKeyInfo]: ...


class UsageStore(Protocol):
    """Counts a tenant's costly operations per fixed window, so a key can be budgeted (ADR-043).

    `increment` must be ATOMIC and return the count INCLUDING this call. A read-then-write
    store would let two concurrent requests both see the limit minus one and both pass, which
    is the only failure mode a quota has that a test would not notice - under load it simply
    leaks, quietly, in the direction of serving too much.

    The count is per (tenant, bucket, window), never per key: two keys of one tenant share
    its budget, because the budget belongs to whoever the corpus belongs to and a client that
    wanted more by minting a second key would otherwise get it.
    """

    async def increment(self, tenant_id: str, bucket: str, window_seconds: int,
                        window_start: datetime) -> int: ...

    async def prune(self, older_than: datetime) -> int:
        """Drops windows that have closed; a minute window is 1440 rows a day per bucket."""
        ...


class BlobStore(Protocol):
    """Uploaded files by key, e.g. `<tenant>/<doc_id>.pdf` (ADR-003). Local folder now, S3-compatible later."""

    async def put(self, key: str, data: bytes) -> None: ...

    def local_copy(self, key: str) -> AbstractAsyncContextManager[Path]:
        """A local file path for the blob while the context is open (parsers need a path)"""
        ...

    async def delete(self, key: str) -> None: ...


class LLMGateway(Protocol):
    async def complete(self, system: str, user: str, temperature: float = 0.1, max_tokens: int = 1000) -> str: ...

    def stream(self, system: str, user: str, temperature: float = 0.1,
               max_tokens: int = 1000) -> AsyncIterator[str]:
        """The same answer, in pieces as the provider produces them (ADR-045).

        Declared as `def` returning an AsyncIterator rather than `async def`, because an
        `async def ... yield` implementation IS this type: calling it hands back the
        iterator without awaiting. Declaring it `async def` would instead demand a
        coroutine that returns an iterator, which no adapter here is.

        A piece may be empty - a provider sends keep-alives and metadata-only chunks - and
        callers must treat the concatenation of every piece as the whole answer, because the
        citation markers are only resolvable once it is complete.
        """
        ...


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_text(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class Parser(Protocol):
    def load(self, file_path: str, doc_id: str) -> list[Document]: ...

    def compute_hash(self, file_path: str) -> str: ...


class Extractor(Protocol):
    def extract(self, text: str, chunk_id: str) -> ExtractionResult: ...

    # On the port for the same reason as `Reranker.warm`: whatever starts ingestion calls it
    # without asking which adapter it got. The local adapter pulls ~350 MB of weights off
    # disk on first use, so without this the first chunk of the first upload pays the load
    # inline - and that chunk is a person waiting on an upload (measured 2026-12-14, ADR-051).
    # An adapter with nothing to load implements it as a no-op.
    def warm(self) -> None: ...


class VectorIndex(Protocol):
    """Chunk vectors plus a BM25 keyword index over the same chunks, filtered by tenant"""

    def search(self, query: str, top_k: int, doc_ids: list[str] | None, tenant_id: str,
               min_score: float = 0.5) -> list[RetrievedChunk]: ...

    def keyword_search(self, query: str, top_k: int, doc_ids: list[str] | None,
                       tenant_id: str) -> list[RetrievedChunk]: ...

    def fetch_by_ids(self, chunk_ids: list[str]) -> list[RetrievedChunk]: ...

    def upsert_chunks(self, chunks: list[dict], tenant_id: str) -> None: ...

    def delete_document(self, doc_id: str) -> None: ...


# ADR-003's GraphStore, split into its write side and its read side
class GraphWriter(Protocol):
    def build_from_extraction(self, entities: list[Entity], relationships: list[Relationship],
                              doc_id: str, chunk_id: str, tenant_id: str) -> None: ...

    def mark_chunk_skipped(self, doc_id: str, chunk_id: str, tenant_id: str,
                           reason: str) -> None:
        """Record a chunk whose extraction was skipped on purpose, not lost"""
        ...

    def record_citations(self, doc_id: str, tenant_id: str, own_keys: list[str],
                         cited_keys: list[str]) -> int:
        """What the document IS and what it cites; returns in-corpus citation edges resolved.

        Keys are canonical identifier strings ("arxiv:2502.11371", "doi:10.1145/3394486") so
        the port stays free of the ingestion module's types. Unlike entity extraction this
        needs no LLM, so it is quota-independent and runs even when extraction is skipped.
        """
        ...

    def delete_document_graph(self, doc_id: str) -> None: ...


class GraphSearch(Protocol):
    def search(self, query: str, top_k: int, doc_ids: list[str] | None,
               tenant_id: str) -> list[tuple[str, float]]:
        """(chunk_id, score) pairs, best first, for chunks that mention entities named in the query"""
        ...

    def subgraph(self, tenant_id: str, doc_id: str | None = None, entity_type: str | None = None,
                 limit: int = 100) -> dict:
        """{"nodes": [...], "edges": [...]} for the graph view"""
        ...


class CitationSearch(Protocol):
    """The citation graph, which is a different structure from the entity graph in the same
    store. Kept as its own port because ADR-016 gates the entity graph and this is not it: no
    entity relationship can join two documents (D4) and a citation always does."""

    def related_documents(self, doc_ids: list[str], tenant_id: str, limit: int = 20,
                          max_hops: int = 1) -> list[tuple[str, float, list[str]]]:
        """(doc_id, weight, how) for documents these are connected to, best first.

        `how` names the connections found: `cites`, `cited_by`, `co_cited`, and past the first
        hop `cites@2`, `cited_by@2` and so on, so a caller can tell a chain from an edge.
        `max_hops` counts DOCUMENTS, not relationships: a resolved citation is two edges. Both directions
        are returned because the seed may be either end - the retriever does not know whether
        dense search found the citing paper or the cited one. The seeds themselves are never
        returned. Weight orders the list and nothing more; fusion reads rank, not score.
        """
        ...


class CitationExpansion(Protocol):
    """The citation hop as the evaluation harness and the fuser need it: one ranked list of
    chunks from documents the seeds are cited-connected to. A port because the harness takes
    ports and not the application, and because a test of the harness has to be able to say
    "the hop returned THIS" without standing up a vector index and a graph."""

    def expand(self, query: str, seed_chunks: list[RetrievedChunk], top_k: int, tenant_id: str,
               doc_ids: list[str] | None = None) -> list[RetrievedChunk]: ...


class Reranker(Protocol):
    def rerank(self, chunks: list[RetrievedChunk], query: str) -> list[RetrievedChunk]: ...

    # On the port because startup calls it without asking which adapter it got. A reranker
    # that loads a model on first use makes the first question pay for it, and that cost is
    # the largest single stage of a question (measured 2026-12-12).
    def warm(self) -> None: ...


@dataclass
class Retrieval:
    """What a retriever hands back, and the Retriever port's half of the contract.

    It lives here rather than in `retrieval/` because a port may not name a type from an
    adapter: `services/` would then depend on the adapter it was written to avoid. The
    adapter imports it from here, so `from retrieval.hybrid_retriever import Retrieval`
    still resolves.
    """
    context: str          # exactly what the LLM reads
    chunks: list[RetrievedChunk]                             # the ranked top_k: retrieval's output
    breakdown: dict[str, int] = field(default_factory=dict)  # retriever -> chunks it contributed
    # The chunks `context` actually holds, in marker order - `[n]` is the nth of THESE. None
    # means "all of `chunks`", which is what a retriever that cannot truncate returns. Kept
    # apart from `chunks` because the evaluation harness scores `chunks` as retrieval's output,
    # and shrinking that would silently restate every recall@k this project has recorded.
    context_chunks: list[RetrievedChunk] | None = None
    # Retrievers that were asked and failed, so this answer was assembled without them. A
    # failed retriever contributes 0 chunks to `breakdown`, which reads exactly like one that
    # found nothing - that is how an unreachable Neo4j survives for weeks. Named here so the
    # caller can tell a degraded answer from a thin one.
    degraded: list[str] = field(default_factory=list)

    @property
    def prompt_chunks(self) -> list[RetrievedChunk]:
        """What a citation marker indexes into: never a chunk the model was not shown."""
        return self.chunks if self.context_chunks is None else self.context_chunks


class Retriever(Protocol):
    """The whole query pipeline behind one call (ADR-003 decision 8).

    `services/chat_service.py` named the concrete `HybridRetriever` for want of this port,
    which is why a test's fake retriever has never type-checked against it.
    """

    async def retrieve(self, query: str, top_k: int, doc_ids: list[str] | None, tenant_id: str,
                       use_graph: bool = True) -> Retrieval: ...


class Span(Protocol):
    """A stage in progress. `set` is for numbers known only once the stage has run."""

    def set(self, **fields: object) -> None: ...


class Telemetry(Protocol):
    """Stage timings (ADR-003). `core/telemetry.py` logs them; the port is the seam an
    OpenTelemetry adapter would use later without a service changing."""

    def span(self, name: str, **fields: object) -> AbstractContextManager[Span]: ...
