"""In-memory adapters for unit tests. Each one passes the same contract tests
as its real adapter (test_document_repository.py)."""
from core.ports import INGESTION_STAGES
from models.document import Chunk, DocumentMetadata, JobInfo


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
