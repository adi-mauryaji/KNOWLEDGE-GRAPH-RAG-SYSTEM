"""The extract stage skips bibliography chunks and says so, instead of silently losing them."""

import asyncio

import pytest

from models.document import Chunk
from models.graph import Entity, ExtractionResult
from services.ingestion_service import IngestionService

REFERENCE_TEXT = (
    "[4] A. Author, \"A title,\" IEEE Trans. Ind. Informat., vol. 15, no. 4, pp. 2405-2415, 2019. "
    "[Online]. Available: https://example.org/ Accessed: 2019-08-29."
)
PROSE_TEXT = (
    "A Digital Twin is only a Digital Twin when the physical object and its digital counterpart "
    "are fully integrated in both directions, which earlier work [439]-[441] does not require."
)


class FakeExtractor:
    def __init__(self):
        self.seen = []

    def extract(self, text, chunk_id):
        self.seen.append(text)
        return ExtractionResult(chunk_id=chunk_id, entities=[Entity(name="Digital Twin", type="Concept")],
                                relationships=[])


class FakeGraphWriter:
    def __init__(self):
        self.built, self.skipped = [], []

    def build_from_extraction(self, entities, relationships, doc_id, chunk_id, tenant_id):
        self.built.append(chunk_id)

    def mark_chunk_skipped(self, doc_id, chunk_id, tenant_id, reason):
        self.skipped.append((chunk_id, reason))

    def delete_document_graph(self, doc_id):
        pass


def chunks():
    return [
        Chunk(chunk_id="prose", doc_id="d", text=PROSE_TEXT, filename="p.pdf", chunk_index=0),
        Chunk(chunk_id="refs", doc_id="d", text=REFERENCE_TEXT, filename="p.pdf", chunk_index=1),
    ]


def service(extractor, writer, *, skip_references):
    # Only the extract stage is exercised, so the other ports are never called.
    return IngestionService(
        parser=None, chunker=None, vector_index=None, extractor=extractor,  # type: ignore[arg-type]
        graph_writer=writer, repository=None, job_queue=None, blob_store=None,  # type: ignore[arg-type]
        skip_references=skip_references,
    )


def test_reference_chunk_is_skipped_and_prose_is_extracted():
    extractor, writer = FakeExtractor(), FakeGraphWriter()
    svc = service(extractor, writer, skip_references=True)

    entities, rels, errors, skipped = asyncio.run(
        svc._extract_and_build_graph(chunks(), "d", "t"))

    assert extractor.seen == [PROSE_TEXT]        # the bibliography never reached the LLM
    assert writer.built == ["prose"]
    assert writer.skipped == [("refs", "reference list")]
    assert (entities, rels, errors, skipped) == (1, 0, [], 1)


def test_skipped_chunk_is_recorded_so_it_does_not_read_as_a_loss():
    # L-015: a deliberate skip and a failed extraction both leave a chunk with no entities,
    # so the skip has to be written down where the graph is read.
    writer = FakeGraphWriter()
    asyncio.run(service(FakeExtractor(), writer, skip_references=True)
                ._extract_and_build_graph(chunks(), "d", "t"))
    assert [chunk_id for chunk_id, _ in writer.skipped] == ["refs"]


def test_filter_off_extracts_every_chunk():
    extractor, writer = FakeExtractor(), FakeGraphWriter()
    _, _, _, skipped = asyncio.run(
        service(extractor, writer, skip_references=False)._extract_and_build_graph(chunks(), "d", "t"))
    assert len(extractor.seen) == 2
    assert skipped == 0
    assert writer.skipped == []


def test_marker_threshold_zero_keeps_every_chunk_even_with_the_flag_on():
    extractor, writer = FakeExtractor(), FakeGraphWriter()
    svc = service(extractor, writer, skip_references=True)
    svc.reference_markers = 0
    _, _, _, skipped = asyncio.run(svc._extract_and_build_graph(chunks(), "d", "t"))
    assert len(extractor.seen) == 2 and skipped == 0


def test_all_prose_chunks_failing_still_raises_on_the_attempted_count():
    # The "failed for all N" guard must count attempted chunks, not total chunks, or a
    # document that is mostly bibliography would never trip it.
    class Failing(FakeExtractor):
        def extract(self, text, chunk_id):
            return ExtractionResult(chunk_id=chunk_id, error="429")

    _, _, errors, skipped = asyncio.run(
        service(Failing(), FakeGraphWriter(), skip_references=True)
        ._extract_and_build_graph(chunks(), "d", "t"))
    attempted = len(chunks()) - skipped
    assert len(errors) == attempted == 1
