"""The backfill's plan and its bookkeeping (ADR-042).

This script writes to the graph of a corpus that took two days to ingest, so the parts worth
pinning are the ones that decide what it touches: which chunks it extracts, which it records
as a deliberate skip, what it does on a second run, and what it leaves on the document row
and the stage row afterwards. The model is a fake here — none of that needs 843 MB.
"""
from types import SimpleNamespace

import pytest

import backfill_graph
from backfill_graph import Backfill
from models.document import Chunk, DocumentMetadata
from models.graph import Entity, ExtractionResult
from fakes import InMemoryDocumentRepository
from utils.config import Settings

TENANT = "default"
# Three bibliographic markers is what `looks_like_reference_list` needs at the default setting
BIBLIOGRAPHY = "J. Doe, Vol. 3, pp. 11-19, doi:10.1/x, in Proc. of Things"
PROSE = "The reasonable expectation of privacy was the holding in this case."


class FakeGraphWriter:

    def __init__(self):
        self.written: list[tuple[str, int]] = []
        self.skipped: list[tuple[str, str]] = []

    def build_from_extraction(self, entities, relationships, doc_id, chunk_id, tenant_id):
        self.written.append((chunk_id, len(entities)))

    def mark_chunk_skipped(self, doc_id, chunk_id, tenant_id, reason):
        self.skipped.append((chunk_id, reason))


class FakeExtractor:
    """Two entities a chunk, or an error for the chunk ids named."""

    def __init__(self, failing: tuple[str, ...] = ()):
        self.failing = failing
        self.seen: list[str] = []

    def extract(self, text: str, chunk_id: str) -> ExtractionResult:
        self.seen.append(chunk_id)
        if chunk_id in self.failing:
            return ExtractionResult(chunk_id=chunk_id, entities=[], error="out of memory")
        return ExtractionResult(chunk_id=chunk_id, entities=[
            Entity(name=f"{chunk_id}-alpha", type="Concept"),
            Entity(name=f"{chunk_id}-beta", type="Technology"),
        ])


async def corpus(repository: InMemoryDocumentRepository, texts: list[str],
                 entities_already: int = 0) -> DocumentMetadata:
    meta = DocumentMetadata(filename="paper.pdf", file_hash="h", file_size_bytes=1,
                            total_pages=1, total_chunks=len(texts), status="completed",
                            entities_extracted=entities_already)
    await repository.add(meta, TENANT)
    await repository.replace_chunks(meta.doc_id, [
        Chunk(chunk_id=f"c{i}", doc_id=meta.doc_id, text=text, chunk_index=i,
              filename="paper.pdf") for i, text in enumerate(texts)], TENANT)
    return meta


def runner(repository, graph, extractor, **flags) -> Backfill:
    args = SimpleNamespace(doc=None, force=False, limit=0, quiet=True, every=25, dry_run=False,
                           json=None, tenant=TENANT)
    for key, value in flags.items():
        setattr(args, key, value)
    services = SimpleNamespace(
        ingestion=SimpleNamespace(repository=repository, extractor=extractor),
        graph_store=graph)
    settings = Settings.model_construct(EXTRACTION_SKIP_REFERENCES=True,
                                        EXTRACTION_REFERENCE_MARKERS=3,
                                        EXTRACTION_PROVIDER="gliner")
    return Backfill(services, settings, args)


@pytest.fixture
def nothing_extracted(monkeypatch):
    """The graph holds nothing for any document yet."""
    monkeypatch.setattr(backfill_graph, "extracted_chunk_ids", lambda doc_id, tenant: set())


class TestPlan:

    async def test_bibliography_is_counted_out_not_extracted(self, nothing_extracted):
        """The pipeline skips reference lists (L-016); a backfill that did not would build a
        different graph from the one the pipeline builds, which is the point of neither."""
        repository = InMemoryDocumentRepository()
        meta = await corpus(repository, [PROSE, BIBLIOGRAPHY, PROSE])
        back = runner(repository, FakeGraphWriter(), FakeExtractor())

        (planned, todo, skip), = await back.plan(TENANT)

        assert planned.doc_id == meta.doc_id
        assert [c.chunk_id for c in todo] == ["c0", "c2"]
        assert skip == 1
        assert back.planned_chunks == 2

    async def test_a_chunk_the_graph_already_has_is_not_planned(self, monkeypatch):
        repository = InMemoryDocumentRepository()
        await corpus(repository, [PROSE, PROSE, PROSE])
        monkeypatch.setattr(backfill_graph, "extracted_chunk_ids",
                            lambda doc_id, tenant: {"c0", "c1"})
        back = runner(repository, FakeGraphWriter(), FakeExtractor())

        (_meta, todo, _skip), = await back.plan(TENANT)
        assert [c.chunk_id for c in todo] == ["c2"]

    async def test_force_extracts_what_the_graph_already_has(self, monkeypatch):
        repository = InMemoryDocumentRepository()
        await corpus(repository, [PROSE, PROSE])
        monkeypatch.setattr(backfill_graph, "extracted_chunk_ids",
                            lambda doc_id, tenant: {"c0", "c1"})
        back = runner(repository, FakeGraphWriter(), FakeExtractor(), force=True)

        (_meta, todo, _skip), = await back.plan(TENANT)
        assert [c.chunk_id for c in todo] == ["c0", "c1"]

    async def test_a_finished_document_drops_out_of_the_plan(self, monkeypatch):
        """Nothing to extract and nothing to skip, so a second run has no work at all."""
        repository = InMemoryDocumentRepository()
        await corpus(repository, [PROSE, PROSE])
        monkeypatch.setattr(backfill_graph, "extracted_chunk_ids",
                            lambda doc_id, tenant: {"c0", "c1"})
        assert await runner(repository, FakeGraphWriter(), FakeExtractor()).plan(TENANT) == []


class TestRun:

    async def test_entities_are_written_and_the_skip_is_recorded(self, nothing_extracted):
        repository = InMemoryDocumentRepository()
        meta = await corpus(repository, [PROSE, BIBLIOGRAPHY])
        graph, extractor = FakeGraphWriter(), FakeExtractor()
        back = runner(repository, graph, extractor)
        (_m, todo, skip), = await back.plan(TENANT)

        result = await back.run_document(meta, todo, skip, TENANT)

        assert extractor.seen == ["c0"]
        assert graph.written == [("c0", 2)]
        assert graph.skipped == [("c1", "reference list")]
        assert (result["entities"], result["relationships"], result["errors"]) == (2, 0, 0)
        assert result["distinct_names"] == 2
        assert (await repository.get_stages(meta.doc_id))["extract"] == ("done", None)

    async def test_counts_are_added_to_what_the_first_run_recorded(self, nothing_extracted):
        """The document row's totals are the corpus's history, not this run's claim."""
        repository = InMemoryDocumentRepository()
        meta = await corpus(repository, [PROSE], entities_already=7)
        back = runner(repository, FakeGraphWriter(), FakeExtractor())

        await back.run_document(meta, [c for c in await repository.list_chunks(meta.doc_id, TENANT)],
                                0, TENANT)

        stored = await repository.get(meta.doc_id, TENANT)
        assert stored is not None and stored.entities_extracted == 9

    async def test_a_document_whose_every_chunk_failed_is_marked_failed(self, nothing_extracted):
        """A failed extraction must not read as "this document has no entities" (L-016)."""
        repository = InMemoryDocumentRepository()
        meta = await corpus(repository, [PROSE, PROSE])
        graph = FakeGraphWriter()
        back = runner(repository, graph, FakeExtractor(failing=("c0", "c1")))
        chunks = await repository.list_chunks(meta.doc_id, TENANT)

        result = await back.run_document(meta, chunks, 0, TENANT)

        assert graph.written == []
        assert result["errors"] == 2 and result["stage"] == "failed"
        stage, error = (await repository.get_stages(meta.doc_id))["extract"]
        assert (stage, error) == ("failed", "2 chunks failed")

    async def test_one_bad_chunk_does_not_fail_the_document(self, nothing_extracted):
        repository = InMemoryDocumentRepository()
        meta = await corpus(repository, [PROSE, PROSE])
        back = runner(repository, FakeGraphWriter(), FakeExtractor(failing=("c0",)))
        chunks = await repository.list_chunks(meta.doc_id, TENANT)

        result = await back.run_document(meta, chunks, 0, TENANT)

        assert result["errors"] == 1 and result["entities"] == 2
        assert (await repository.get_stages(meta.doc_id))["extract"] == ("done", "1 chunks failed")
