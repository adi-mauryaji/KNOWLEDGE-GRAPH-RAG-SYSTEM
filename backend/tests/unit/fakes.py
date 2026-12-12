"""In-memory adapters for unit tests. Each one passes the same contract tests
as its real adapter (test_document_repository.py, test_api_key_store.py)."""
from dataclasses import replace
from datetime import datetime, timezone
from typing import Literal

from core.api_keys import ApiKeyInfo, matches, mint, prefix_of
from core.ports import INGESTION_STAGES
from models.document import Chunk, DocumentMetadata, JobInfo, RetrievedChunk


class InMemoryDocumentRepository:

    def __init__(self):
        self.documents: dict[str, tuple[str, DocumentMetadata]] = {}
        self.chunks: dict[str, list[Chunk]] = {}
        self.stages: dict[str, dict[str, tuple[str, str | None]]] = {}

    def _owned(self, doc_id: str, tenant_id: str) -> DocumentMetadata | None:
        entry = self.documents.get(doc_id)
        return entry[1] if entry and entry[0] == tenant_id else None

    async def add(self, meta: DocumentMetadata, tenant_id: str) -> None:
        self.documents[meta.doc_id] = (tenant_id, meta.model_copy())
        self.stages[meta.doc_id] = {stage: ("pending", None) for stage in INGESTION_STAGES}

    async def get(self, doc_id: str, tenant_id: str) -> DocumentMetadata | None:
        meta = self._owned(doc_id, tenant_id)
        return meta.model_copy() if meta else None

    async def find_by_hash(self, file_hash: str, tenant_id: str) -> DocumentMetadata | None:
        if not file_hash:
            return None
        for owner, meta in self.documents.values():
            if owner == tenant_id and meta.file_hash == file_hash:
                return meta.model_copy()
        return None

    async def list_for_tenant(self, tenant_id: str) -> list[DocumentMetadata]:
        docs = [meta.model_copy() for tenant, meta in self.documents.values() if tenant == tenant_id]
        return sorted(docs, key=lambda m: m.uploaded_at, reverse=True)

    async def update(self, meta: DocumentMetadata, tenant_id: str) -> None:
        if self._owned(meta.doc_id, tenant_id):
            self.documents[meta.doc_id] = (tenant_id, meta.model_copy())

    async def delete(self, doc_id: str, tenant_id: str) -> bool:
        if not self._owned(doc_id, tenant_id):
            return False
        del self.documents[doc_id]
        self.chunks.pop(doc_id, None)
        self.stages.pop(doc_id, None)
        return True

    async def replace_chunks(self, doc_id: str, chunks: list[Chunk], tenant_id: str) -> None:
        if self._owned(doc_id, tenant_id):
            self.chunks[doc_id] = [chunk.model_copy() for chunk in chunks]

    async def list_chunks(self, doc_id: str, tenant_id: str) -> list[Chunk]:
        meta = self._owned(doc_id, tenant_id)
        if not meta:
            return []
        chunks = sorted(self.chunks.get(doc_id, []), key=lambda c: c.chunk_index)
        return [c.model_copy(update={"chunk_total": len(chunks), "filename": meta.filename}) for c in chunks]

    async def set_stage(self, doc_id: str, stage: str, status: str, error: str | None = None) -> None:
        if doc_id in self.stages:
            self.stages[doc_id][stage] = (status, error)

    async def get_stages(self, doc_id: str) -> dict[str, tuple[str, str | None]]:
        return dict(self.stages.get(doc_id, {}))


class FakeJobQueue:
    """Records enqueued jobs; nothing runs until a test calls the pipeline itself."""

    def __init__(self):
        self.jobs: list[tuple[int, str, str]] = []

    async def enqueue_ingestion(self, doc_id: str, tenant_id: str) -> int:
        job_id = len(self.jobs) + 1
        self.jobs.append((job_id, doc_id, tenant_id))
        return job_id

    async def latest_job(self, doc_id: str) -> JobInfo | None:
        ids = [job_id for job_id, d, _ in self.jobs if d == doc_id]
        return JobInfo(id=ids[-1], status="todo", attempts=0) if ids else None


def chunk(chunk_id: str, score: float = 0.0, text: str = "unrelated words",
          source: Literal["vector", "keyword", "graph", "hybrid"] = "vector") -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, doc_id="d1", text=text, filename="f.pdf",
                          page_number=1, score=score, source=source)


class FakeVectorIndex:
    def __init__(self, hits=(), keyword_hits=(), by_id=None):
        self.hits, self.keyword_hits, self.by_id = list(hits), list(keyword_hits), by_id or {}
        self.search_calls, self.keyword_calls, self.upserted, self.deleted = [], [], [], []
        self.tenants = []

    def search(self, query, top_k, doc_ids, tenant_id, min_score=0.5):
        self.search_calls.append((query, top_k, doc_ids, tenant_id, min_score))
        return [c.model_copy() for c in self.hits]

    def keyword_search(self, query, top_k, doc_ids, tenant_id):
        self.keyword_calls.append((query, top_k, doc_ids, tenant_id))
        return [c.model_copy() for c in self.keyword_hits]

    def fetch_by_ids(self, chunk_ids):
        return [self.by_id[i].model_copy() for i in chunk_ids if i in self.by_id]

    def upsert_chunks(self, chunks, tenant_id):
        if getattr(self, "fail_next", False):
            self.fail_next = False
            raise ConnectionError("qdrant down")
        self.upserted.extend(chunks)
        self.tenants.append(tenant_id)

    def delete_document(self, doc_id):
        self.deleted.append(doc_id)


class FakeGraphSearch:
    def __init__(self, hits=()):
        self.hits, self.calls = list(hits), []

    def search(self, query, top_k, doc_ids, tenant_id):
        self.calls.append((query, top_k, doc_ids, tenant_id))
        return self.hits

    def subgraph(self, tenant_id, doc_id=None, entity_type=None, limit=100):
        return {"nodes": [], "edges": []}


class InMemoryApiKeyStore:
    """The ApiKeyStore port without Postgres. Stores hashes, like the real one: a fake that
    kept the keys themselves would let a test pass that the Postgres adapter fails."""

    def __init__(self):
        self.rows: list[ApiKeyInfo] = []
        self.hashes: dict[str, str] = {}  # key_hash -> prefix

    async def tenant_for_key(self, key: str) -> str | None:
        prefix = prefix_of(key)
        if prefix is None:
            return None
        for row in self.rows:
            if row.prefix == prefix and row.active and matches(key, self._hash_of(row.prefix)):
                return row.tenant_id
        return None

    def _hash_of(self, prefix: str) -> str:
        return next(h for h, p in self.hashes.items() if p == prefix)

    async def create(self, tenant_id: str, label: str = "") -> str:
        minted = mint()
        self.hashes[minted.key_hash] = minted.prefix
        self.rows.append(ApiKeyInfo(prefix=minted.prefix, tenant_id=tenant_id, label=label,
                                    created_at=datetime.now(timezone.utc)))
        return minted.key

    async def revoke(self, prefix: str) -> bool:
        for i, row in enumerate(self.rows):
            if row.prefix == prefix and row.active:
                self.rows[i] = replace(row, revoked_at=datetime.now(timezone.utc))
                return True
        return False

    async def list_keys(self, tenant_id: str | None = None) -> list[ApiKeyInfo]:
        return [row for row in self.rows if tenant_id is None or row.tenant_id == tenant_id]


class InMemoryUsageStore:
    """The UsageStore port without Postgres (ADR-043).

    The real adapter's whole correctness is that its increment is one atomic statement, and
    a dict cannot demonstrate that - so this fake does not pretend to. What it does promise
    is the same CONTRACT: the number it returns includes the call that asked, which is what
    every caller depends on. `calls` records what was charged so a test can assert that a
    refused request still consumed its slot.
    """

    def __init__(self):
        self.counts: dict[tuple[str, str, int, datetime], int] = {}
        self.calls: list[tuple[str, str, int]] = []
        self.fail = False  # set by a test to prove the HTTP seam fails OPEN

    async def increment(self, tenant_id: str, bucket: str, window_seconds: int,
                        window_start: datetime) -> int:
        if self.fail:
            raise RuntimeError("usage store unavailable")
        self.calls.append((tenant_id, bucket, window_seconds))
        key = (tenant_id, bucket, window_seconds, window_start)
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def prune(self, older_than: datetime) -> int:
        stale = [k for k in self.counts if k[3] < older_than]
        for k in stale:
            del self.counts[k]
        return len(stale)
