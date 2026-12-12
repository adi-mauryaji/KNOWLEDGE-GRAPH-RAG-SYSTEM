"""Contract tests for the DocumentRepository port (ADR-003 decision 10): the same
tests run against the in-memory fake and against Postgres. The `postgres_url` and
`backend` fixtures live in conftest.py, because test_api_key_store.py runs the same
two ways against the same test database. Skipped when Postgres is not reachable."""
import uuid
from datetime import datetime, timezone

import pytest
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import create_async_engine

from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from core.ids import uuid7
from core.ports import INGESTION_STAGES
from db.document_repository import PostgresDocumentRepository
from db.models import Base, is_app_object
from db.session import create_session_factory
from fakes import InMemoryDocumentRepository
from models.document import Chunk, DocumentMetadata


@pytest.fixture
async def repository(backend):
    if backend is None:
        yield InMemoryDocumentRepository()
        return
    engine = create_async_engine(backend)
    yield PostgresDocumentRepository(create_session_factory(engine))
    await engine.dispose()


def tenant() -> str:
    return f"t-{uuid.uuid4()}"


def make_meta(**values) -> DocumentMetadata:
    """Defaults a caller may override, file_hash included (ADR-044 reads that column)."""
    return DocumentMetadata(**{"doc_id": str(uuid7()), "filename": "a.pdf", "file_hash": "",
                               "file_size_bytes": 10, "total_pages": 0, **values})


async def test_add_get_list_and_tenant_isolation(repository):
    mine, other = tenant(), tenant()
    meta = make_meta()
    await repository.add(meta, mine)

    got = await repository.get(meta.doc_id, mine)
    assert got is not None
    assert (got.doc_id, got.filename, got.status, got.file_size_bytes) == (meta.doc_id, "a.pdf", "processing", 10)
    assert [d.doc_id for d in await repository.list_for_tenant(mine)] == [meta.doc_id]
    assert await repository.get(meta.doc_id, other) is None
    assert await repository.list_for_tenant(other) == []


async def test_list_is_newest_first(repository):
    mine = tenant()
    old = make_meta(uploaded_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    new = make_meta(uploaded_at=datetime(2026, 2, 1, tzinfo=timezone.utc))
    await repository.add(old, mine)
    await repository.add(new, mine)

    assert [d.doc_id for d in await repository.list_for_tenant(mine)] == [new.doc_id, old.doc_id]


async def test_update_persists_progress(repository):
    mine = tenant()
    meta = make_meta()
    await repository.add(meta, mine)
    finished = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    meta = meta.model_copy(update={"status": "completed", "total_pages": 2, "total_chunks": 3,
                                   "entities_extracted": 4, "relationships_extracted": 1,
                                   "file_hash": "h", "processed_at": finished})
    await repository.update(meta, mine)

    got = await repository.get(meta.doc_id, mine)
    assert got is not None
    assert (got.status, got.total_pages, got.total_chunks, got.entities_extracted,
            got.relationships_extracted, got.file_hash) == ("completed", 2, 3, 4, 1, "h")
    assert got.processed_at == finished


async def test_new_document_has_pending_stages_that_move(repository):
    meta = make_meta()
    await repository.add(meta, tenant())
    assert await repository.get_stages(meta.doc_id) == {s: ("pending", None) for s in INGESTION_STAGES}

    await repository.set_stage(meta.doc_id, "parse", "running")
    await repository.set_stage(meta.doc_id, "parse", "done")
    await repository.set_stage(meta.doc_id, "chunk", "failed", "boom")
    await repository.set_stage(meta.doc_id, "extract", "skipped")

    assert await repository.get_stages(meta.doc_id) == {
        "parse": ("done", None), "chunk": ("failed", "boom"),
        "embed": ("pending", None), "extract": ("skipped", None),
    }


async def test_chunks_round_trip_and_go_with_the_document(repository):
    mine = tenant()
    meta = make_meta()
    await repository.add(meta, mine)
    chunks = [Chunk(doc_id=meta.doc_id, text=f"t{i}", chunk_index=i, page_number=1, filename="x")
              for i in (1, 0)]
    await repository.replace_chunks(meta.doc_id, chunks, mine)

    listed = await repository.list_chunks(meta.doc_id, mine)
    assert [(c.text, c.chunk_index, c.chunk_total, c.filename) for c in listed] == [
        ("t0", 0, 2, "a.pdf"), ("t1", 1, 2, "a.pdf")]
    assert {c.chunk_id for c in listed} == {c.chunk_id for c in chunks}
    assert await repository.list_chunks(meta.doc_id, tenant()) == []

    assert await repository.delete(meta.doc_id, mine) is True
    assert await repository.get(meta.doc_id, mine) is None
    assert await repository.list_chunks(meta.doc_id, mine) == []
    assert await repository.get_stages(meta.doc_id) == {}
    assert await repository.delete(meta.doc_id, mine) is False


async def test_replace_chunks_drops_the_previous_set(repository):
    mine = tenant()
    meta = make_meta()
    await repository.add(meta, mine)
    await repository.replace_chunks(meta.doc_id, [Chunk(doc_id=meta.doc_id, text="old", filename="a.pdf")], mine)
    new = [Chunk(doc_id=meta.doc_id, text="new", chunk_index=0, filename="a.pdf")]
    await repository.replace_chunks(meta.doc_id, new, mine)

    assert [(c.chunk_id, c.text) for c in await repository.list_chunks(meta.doc_id, mine)] == [
        (new[0].chunk_id, "new")]
    await repository.replace_chunks(meta.doc_id, [], mine)
    assert await repository.list_chunks(meta.doc_id, mine) == []


async def test_delete_respects_the_tenant(repository):
    mine = tenant()
    meta = make_meta()
    await repository.add(meta, mine)

    assert await repository.delete(meta.doc_id, tenant()) is False
    assert await repository.get(meta.doc_id, mine) is not None


@pytest.mark.integration
async def test_migration_matches_the_models(postgres_url):
    """The hand-written migration builds exactly the tables db/models.py describes"""
    engine = create_async_engine(postgres_url)
    async with engine.connect() as conn:
        diff = await conn.run_sync(lambda c: compare_metadata(
            MigrationContext.configure(c, opts={"include_name": is_app_object}), Base.metadata))
        # every foreign key column leads some index (postgres-best-practices: FK indexes)
        leading = await conn.run_sync(lambda c: {
            table: {i["column_names"][0] for i in inspect(c).get_indexes(table)}
            | set(inspect(c).get_pk_constraint(table)["constrained_columns"][:1])
            for table in ("chunks", "ingestion_stages")
        })
    await engine.dispose()
    assert diff == []
    assert all("document_id" in columns for columns in leading.values())


@pytest.mark.integration
async def test_procrastinate_queue_defers_runs_and_reports_jobs(postgres_url):
    """The real adapter: one waiting job per document, the worker hands it to the pipeline"""
    from procrastinate.exceptions import AlreadyEnqueued
    from jobs.procrastinate_queue import ProcrastinateJobQueue, create_queue_app

    class RecordingIngestion:
        def __init__(self):
            self.runs = []

        async def run_pipeline(self, doc_id, tenant_id):
            self.runs.append((doc_id, tenant_id))

    app = create_queue_app(postgres_url)
    queue, ingestion, doc_id = ProcrastinateJobQueue(app), RecordingIngestion(), str(uuid7())
    async with app.open_async():
        assert await queue.latest_job(doc_id) is None
        job_id = await queue.enqueue_ingestion(doc_id, "t1")
        with pytest.raises(AlreadyEnqueued):
            await queue.enqueue_ingestion(doc_id, "t1")
        before = await queue.latest_job(doc_id)

        await app.run_worker_async(queues=["ingestion"], wait=False, install_signal_handlers=False,
                                   additional_context={"ingestion": ingestion})
        after = await queue.latest_job(doc_id)

    assert before is not None and (before.id, before.status, before.attempts) == (job_id, "todo", 0)
    assert ingestion.runs == [(doc_id, "t1")]
    assert after is not None and (after.id, after.status) == (job_id, "succeeded")


# --- find_by_hash: the column written since ADR-008 and read since ADR-044 ----------------

async def test_find_by_hash_finds_this_tenants_document(repository):
    mine = tenant()
    meta = make_meta(file_hash="abc123")
    await repository.add(meta, mine)

    found = await repository.find_by_hash("abc123", mine)

    assert found is not None and found.doc_id == meta.doc_id
    assert await repository.find_by_hash("different", mine) is None


async def test_find_by_hash_never_crosses_a_tenant(repository):
    """The safety of the whole feature. A cross-tenant match would tell one client that
    another holds a file, and would hand them its doc_id."""
    mine, other = tenant(), tenant()
    await repository.add(make_meta(file_hash="shared"), mine)

    assert await repository.find_by_hash("shared", mine) is not None
    assert await repository.find_by_hash("shared", other) is None


async def test_an_empty_hash_never_matches(repository):
    """Rows written before the hash was recorded carry an empty one; they must not all
    look like copies of each other."""
    mine = tenant()
    await repository.add(make_meta(file_hash=""), mine)
    await repository.add(make_meta(file_hash=""), mine)

    assert await repository.find_by_hash("", mine) is None
