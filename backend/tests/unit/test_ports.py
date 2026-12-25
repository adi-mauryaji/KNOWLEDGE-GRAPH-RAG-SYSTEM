import inspect
import re
from io import BytesIO
from unittest.mock import MagicMock

import pytest
from fastapi import UploadFile
from llama_index.core import Document

from core import ports, telemetry
from core.telemetry import LogTelemetry, NullTelemetry
from embeddings.bge_embedder import BGEEmbedder
from embeddings.gemini_embedder import GeminiEmbedder
from embeddings.openai_embedder import OpenAIEmbedder
from graph.entity_extractor import EntityExtractor
from graph.gliner_extractor import GLiNERExtractor
from graph.neo4j_graph_store import Neo4jGraphStore
from ingestion.chunker import Chunker, ChunkingStrategy
from ingestion.pdf_loader import PDFLoader
from llm.gemini_llm import GeminiLLM
from llm.openai_llm import OpenAILLM
from llm.prompt_templates import RAG_SYSTEM_PROMPT
from models.document import DocumentMetadata, RetrievedChunk
from models.graph import Entity, ExtractionResult, Relationship
from retrieval.hybrid_retriever import HybridRetriever, Retrieval
from retrieval.citation_retriever import CitationRetriever
from retrieval.context_builder import ContextBuilder
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.reranker import PassThroughReranker
from core.file_hash import content_hash
from db.api_key_store import PostgresApiKeyStore
from db.usage_store import PostgresUsageStore
from db.document_repository import PostgresDocumentRepository
from fakes import (FakeGraphSearch, FakeJobQueue, FakeVectorIndex, InMemoryApiKeyStore, InMemoryUsageStore,
                   InMemoryDocumentRepository, chunk)
from jobs.procrastinate_queue import ProcrastinateJobQueue
from storage.local_blob_store import LocalBlobStore
from services.chat_service import NO_ANSWER, ChatService
from services.ingestion_service import IngestionService
from vector_store.vector_retriever import VectorRetriever

ADAPTERS = [
    (ports.DocumentRepository, PostgresDocumentRepository),
    (ports.DocumentRepository, InMemoryDocumentRepository),
    (ports.ApiKeyStore, PostgresApiKeyStore), (ports.ApiKeyStore, InMemoryApiKeyStore),
    (ports.UsageStore, PostgresUsageStore), (ports.UsageStore, InMemoryUsageStore),
    (ports.JobQueue, ProcrastinateJobQueue), (ports.JobQueue, FakeJobQueue),
    (ports.BlobStore, LocalBlobStore),
    (ports.LLMGateway, OpenAILLM), (ports.LLMGateway, GeminiLLM),
    (ports.Embedder, BGEEmbedder), (ports.Embedder, OpenAIEmbedder), (ports.Embedder, GeminiEmbedder),
    (ports.Parser, PDFLoader), (ports.Extractor, EntityExtractor),
    (ports.Extractor, GLiNERExtractor),
    (ports.VectorIndex, VectorRetriever),
    (ports.GraphWriter, Neo4jGraphStore), (ports.GraphSearch, Neo4jGraphStore),
    (ports.CitationSearch, Neo4jGraphStore),
    (ports.CitationExpansion, CitationRetriever),
    (ports.Reranker, PassThroughReranker), (ports.Reranker, CrossEncoderReranker),
    (ports.Retriever, HybridRetriever),
    (ports.Telemetry, NullTelemetry), (ports.Telemetry, LogTelemetry),
    (ports.Span, telemetry.Span),
    # The fakes are adapters too: a fake that drifts from its port makes every test that
    # uses it lie, and the type checker never sees it happen.
    (ports.VectorIndex, FakeVectorIndex), (ports.GraphSearch, FakeGraphSearch),
]


def test_every_port_has_at_least_one_adapter_under_contract():
    """ADR-003 item 10 is only true while this holds, so the gap cannot reopen quietly.

    It did reopen: `Retriever`, `Telemetry` and `Span` were added on 2026-12-10 and no
    contract ran against them for a day. A port with no adapter in ADAPTERS is a port whose
    implementations are checked by nothing but the type checker, and pyright does not see a
    fake that drifts after the fact.
    """
    protocols = {name for name, obj in vars(ports).items()
                 if isinstance(obj, type) and getattr(obj, "_is_protocol", False)
                 and obj.__module__ == ports.__name__}
    covered = {port.__name__ for port, _ in ADAPTERS}
    assert protocols - covered == set(), f"ports with no contract: {sorted(protocols - covered)}"


@pytest.mark.parametrize("port, adapter", ADAPTERS, ids=lambda cls: cls.__name__)
def test_adapter_satisfies_port(port, adapter):
    """Contract: every port member exists on the adapter with the same call shape"""
    members = {name: m for name, m in vars(port).items() if not name.startswith("_")}
    assert members
    for name, member in members.items():
        impl = getattr(adapter, name, None)
        assert impl is not None, f"{adapter.__name__} has no {name}"
        if isinstance(member, property):
            assert isinstance(impl, property), f"{adapter.__name__}.{name} is not a property"
            continue
        assert inspect.iscoroutinefunction(impl) == inspect.iscoroutinefunction(member), name
        want = list(inspect.signature(member).parameters)
        got = list(inspect.signature(impl).parameters.values())
        assert [p.name for p in got[:len(want)]] == want, f"{adapter.__name__}.{name}"
        # extra adapter parameters must be optional
        assert all(p.default is not inspect.Parameter.empty for p in got[len(want):])


async def test_hybrid_retriever_fuses_dense_keyword_and_graph():
    vector = FakeVectorIndex(
        hits=[chunk("c1", 0.9), chunk("c2", 0.6)],
        keyword_hits=[chunk("c2", 7.0, source="keyword"), chunk("c4", 3.0, source="keyword")],
        by_id={"c3": chunk("c3", 1.0, source="graph")},
    )
    graph = FakeGraphSearch([("c3", 2.0), ("c2", 1.0)])
    retriever = HybridRetriever(vector, graph, PassThroughReranker(), min_score=0.4, rrf_k=60)

    result = await retriever.retrieve("who made bert", top_k=3, doc_ids=["d1"], tenant_id="t1")

    # every retriever gets the same scope and a deeper pool than top_k
    assert vector.search_calls == [("who made bert", 20, ["d1"], "t1", 0.4)]
    assert vector.keyword_calls == [("who made bert", 20, ["d1"], "t1")]
    assert graph.calls == [("who made bert", 20, ["d1"], "t1")]
    # c2: vector #2 + keyword #1 + graph #2 beats c1 (vector #1 only) and c3 (graph #1 only, text fetched)
    assert [c.chunk_id for c in result.chunks] == ["c2", "c1", "c3"]
    assert result.chunks[0].score == pytest.approx(1 / 62 + 1 / 61 + 1 / 62)
    assert [c.source for c in result.chunks] == ["hybrid", "vector", "graph"]
    assert result.breakdown == {"vector": 2, "keyword": 1, "graph": 2}
    assert "[1] Source: f.pdf" in result.context


async def test_hybrid_retriever_can_skip_the_graph_and_drops_missing_chunks():
    vector = FakeVectorIndex(hits=[chunk("c1")])
    graph = FakeGraphSearch([("gone", 5.0)])
    retriever = HybridRetriever(vector, graph, PassThroughReranker())

    without = await retriever.retrieve("q", top_k=5, doc_ids=None, tenant_id="t1", use_graph=False)
    with_graph = await retriever.retrieve("q", top_k=5, doc_ids=None, tenant_id="t1")

    assert graph.calls == [("q", 20, None, "t1")]
    assert [c.chunk_id for c in without.chunks] == ["c1"]
    assert [c.chunk_id for c in with_graph.chunks] == ["c1"]  # "gone" is in the graph but not in Qdrant


class FakeRetriever:
    def __init__(self, chunks, context="[1] ctx"):
        self.result = Retrieval(context=context, chunks=chunks, breakdown={"vector": len(chunks)})
        self.calls = []

    async def retrieve(self, query, top_k, doc_ids, tenant_id, use_graph=True):
        self.calls.append((query, top_k, doc_ids, tenant_id, use_graph))
        return self.result


class FakeLLM:
    def __init__(self, answer, pieces: list[str] | None = None, fail_after: int | None = None):
        self.answer, self.calls = answer, []
        # Streaming is tested against deliberately awkward splits: a marker cut across two
        # pieces (`[` then `1]`) must still resolve, because a provider splits on tokens
        # and not on anything the citation parser would recognise.
        self.pieces = pieces if pieces is not None else [answer]
        self.fail_after = fail_after

    async def complete(self, system, user, temperature=0.1, max_tokens=1000):
        self.calls.append((system, user))
        return self.answer

    async def stream(self, system, user, temperature=0.1, max_tokens=1000):
        self.calls.append((system, user))
        for n, piece in enumerate(self.pieces):
            if self.fail_after is not None and n == self.fail_after:
                raise RuntimeError("the provider hung up")
            yield piece


async def test_chat_service_without_chunks_skips_the_llm():
    llm = FakeLLM("unused")
    result = await ChatService(FakeRetriever([]), llm).answer_query("q", tenant_id="t1")

    assert (result.answer, result.citations, result.chunks_retrieved) == (NO_ANSWER, [], 0)
    assert llm.calls == []


async def test_chat_service_returns_the_chunks_in_prompt_order():
    """Marker `[n]` means the nth chunk of the context, so the answer-level evidence check needs
    the chunks themselves in that order, not just how many there were."""
    chunks = [chunk("c1"), chunk("c2")]
    retriever = FakeRetriever(chunks)

    result = await ChatService(retriever, FakeLLM("ok [2].")).answer_query("q", tenant_id="t1")

    assert [c.chunk_id for c in result.chunks] == ["c1", "c2"]


async def test_chat_service_returns_the_context_the_model_saw():
    """The answer-level judge has to grade against the exact context, so the result carries it
    rather than the evaluation re-running retrieval and hoping it matches (ADR-011)."""
    retriever = FakeRetriever([chunk("c1")], context="[1] what the model read")

    result = await ChatService(retriever, FakeLLM("ok [1].")).answer_query("q", tenant_id="t1")

    assert result.context == "[1] what the model read"


async def test_chat_service_reports_an_invented_citation():
    """An answer citing `[9]` over two chunks used to read exactly like one citing nothing:
    `extract_citations` dropped the marker. The report is what makes the two distinguishable."""
    llm = FakeLLM("Google built it [9].")
    retriever = FakeRetriever([chunk("c1"), chunk("c2")])

    result = await ChatService(retriever, llm).answer_query("q", tenant_id="t1")

    assert result.citation_report.out_of_range == [9]
    assert result.citation_report.ok is False
    assert result.citations == []  # unchanged: there is no real chunk to cite


async def test_chat_service_cites_retrieved_chunks():
    llm = FakeLLM("BERT came from Google [1].")
    retriever = FakeRetriever([chunk("c1", 0.03, source="hybrid"), chunk("c2", 0.02)])
    service = ChatService(retriever, llm)

    result = await service.answer_query("Who made BERT?", tenant_id="t1", doc_ids=["d1"], top_k=2, use_graph=False)

    assert retriever.calls == [("Who made BERT?", 2, ["d1"], "t1", False)]
    assert result.answer == "BERT came from Google [1]."
    assert llm.calls[0][0] == RAG_SYSTEM_PROMPT
    assert [(c.chunk_id, c.source_type) for c in result.citations] == [("c1", "hybrid")]
    assert (result.chunks_retrieved, result.retrieval_breakdown) == (2, {"vector": 2})


def test_vector_index_deletes_one_document():
    client = MagicMock()
    VectorRetriever(client, embedder=None, collection="col").delete_document("d1")

    kwargs = client.delete.call_args.kwargs
    assert kwargs["collection_name"] == "col"
    condition = kwargs["points_selector"].must[0]
    assert (condition.key, condition.match.value) == ("doc_id", "d1")


def test_vector_index_scopes_every_query_to_the_tenant_and_documents():
    client, embedder = MagicMock(), MagicMock()
    embedder.embed_text.return_value = [0.1, 0.2]
    index = VectorRetriever(client, embedder, "col")

    index.search("q", 5, ["d1", "d2"], "t1", min_score=0.4)
    index.keyword_search("q", 5, None, "t1")

    dense, keyword = (call.kwargs for call in client.query_points.call_args_list)
    assert (dense["query"], dense["score_threshold"], dense["limit"]) == ([0.1, 0.2], 0.4, 5)
    tenant, docs = dense["query_filter"].must
    assert (tenant.key, tenant.match.value) == ("tenant_id", "t1")
    assert (docs.key, docs.match.any) == ("doc_id", ["d1", "d2"])
    assert (keyword["using"], keyword["query"].text) == ("text", "q")
    assert [c.key for c in keyword["query_filter"].must] == ["tenant_id"]


class FakeParser:
    def __init__(self, pages=("BERT was created by Google. It uses transformers.",)):
        self.pages, self.calls = pages, 0

    def load(self, file_path, doc_id):
        self.calls += 1
        # page_index is the parser port's contract: the page's physical position, and the
        # only page number cited downstream. page_label is what the page prints, and a real
        # PDF's can repeat or be roman, so nothing reads it.
        return [Document(text=text, metadata={"page_label": str(i + 1), "page_index": i + 1})
                for i, text in enumerate(self.pages)]

    def compute_hash(self, file_path):
        return "hash"


class FakeExtractor:
    def __init__(self, error=None):
        self.error = error

    def warm(self):
        """Nothing to load, and the fake has to say so: `warm` joined the Extractor port
        in ADR-051 and a fake that drifts from its port makes every test using it lie."""

    def extract(self, text, chunk_id):
        if self.error:
            return ExtractionResult(chunk_id=chunk_id, error=self.error)
        return ExtractionResult(
            chunk_id=chunk_id,
            entities=[Entity(name="BERT", type="Technology"), Entity(name="Google", type="Organization")],
            relationships=[Relationship(source="BERT", target="Google", type="CREATED_BY")],
        )


def make_ingestion(tmp_path, vector=None, graph=None, repository=None, parser=None, extractor=None,
                   jobs=None, skip_extraction=False):
    return IngestionService(
        parser=parser or FakeParser(),
        chunker=Chunker(strategy=ChunkingStrategy("recursive"), chunk_size=512, chunk_overlap=50),
        vector_index=vector or FakeVectorIndex(),
        extractor=extractor or FakeExtractor(),
        graph_writer=graph or MagicMock(),
        repository=repository or InMemoryDocumentRepository(),
        job_queue=jobs or FakeJobQueue(),
        blob_store=LocalBlobStore(str(tmp_path)),
        skip_extraction=skip_extraction,
    )


def pdf_upload():
    return UploadFile(BytesIO(b"%PDF"), filename="a.pdf")


ALL_DONE = {s: ("done", None) for s in ("parse", "chunk", "embed", "extract")}


async def test_upload_saves_records_and_queues_without_processing(tmp_path):
    repo, jobs, parser = InMemoryDocumentRepository(), FakeJobQueue(), FakeParser()
    service = make_ingestion(tmp_path, repository=repo, jobs=jobs, parser=parser)

    result = await service.accept_upload(pdf_upload(), "d1", "t1")

    assert (result.status, result.job_id) == ("queued", 1)
    assert (tmp_path / "t1" / "d1.pdf").read_bytes() == b"%PDF"
    assert jobs.jobs == [(1, "d1", "t1")]
    saved = await repo.get("d1", "t1")
    assert saved is not None and saved.status == "processing"
    assert saved.file_hash == content_hash(b"%PDF"), "the fingerprint exists before any parsing"
    assert set(await repo.get_stages("d1")) == {"parse", "chunk", "embed", "extract"}
    assert parser.calls == 0


async def test_pipeline_runs_every_stage_through_the_ports(tmp_path):
    vector, graph, repo = FakeVectorIndex(), MagicMock(), InMemoryDocumentRepository()
    service = make_ingestion(tmp_path, vector, graph, repo)
    await service.accept_upload(pdf_upload(), "d1", "t1")

    at_upload = await repo.get("d1", "t1")
    await service.run_pipeline("d1", "t1")

    assert vector.upserted[0]["doc_id"] == "d1" and vector.upserted[0]["page_number"] == 1
    assert vector.tenants == ["t1"]
    graph.build_from_extraction.assert_called_once()
    assert graph.build_from_extraction.call_args.args[2:] == ("d1", vector.upserted[0]["chunk_id"], "t1")
    saved = await repo.get("d1", "t1")
    assert saved is not None and saved.status == "completed" and saved.processed_at is not None
    assert (saved.total_chunks, saved.entities_extracted, saved.relationships_extracted) == (1, 2, 1)
    # file_hash is written once, at upload, and the pipeline does not touch it (ADR-044).
    # It used to be set from the parser during the parse stage, which is why the column
    # could not answer "do I already have this?" until after the work was done.
    assert at_upload is not None
    assert saved.file_hash == at_upload.file_hash == content_hash(b"%PDF")
    assert [c.chunk_id for c in await repo.list_chunks("d1", "t1")] == [vector.upserted[0]["chunk_id"]]
    assert await repo.get_stages("d1") == ALL_DONE


async def test_skip_extraction_leaves_the_graph_alone(tmp_path):
    graph, repo = MagicMock(), InMemoryDocumentRepository()
    service = make_ingestion(tmp_path, graph=graph, repository=repo, skip_extraction=True)
    await service.accept_upload(pdf_upload(), "d1", "t1")

    await service.run_pipeline("d1", "t1")

    graph.build_from_extraction.assert_not_called()
    assert (await repo.get_stages("d1"))["extract"] == ("skipped", None)


class BrokenParser(FakeParser):
    def load(self, file_path, doc_id):
        raise ValueError("not a PDF")


async def test_failed_stage_is_recorded_with_its_error(tmp_path):
    vector, repo = FakeVectorIndex(), InMemoryDocumentRepository()
    service = make_ingestion(tmp_path, vector, repository=repo, parser=BrokenParser())
    await service.accept_upload(pdf_upload(), "d1", "t1")

    with pytest.raises(ValueError):
        await service.run_pipeline("d1", "t1")

    saved = await repo.get("d1", "t1")
    assert saved is not None and (saved.status, saved.error_message) == ("failed", "not a PDF")
    assert await repo.get_stages("d1") == {"parse": ("failed", "not a PDF"), "chunk": ("pending", None),
                                           "embed": ("pending", None), "extract": ("pending", None)}
    assert vector.upserted == []


async def test_retry_resumes_after_the_last_finished_stage(tmp_path):
    """Qdrant fails once: the retry re-embeds the stored chunks without parsing or chunking again"""
    vector, repo, parser = FakeVectorIndex(), InMemoryDocumentRepository(), FakeParser()
    vector.fail_next = True
    service = make_ingestion(tmp_path, vector, repository=repo, parser=parser)
    await service.accept_upload(pdf_upload(), "d1", "t1")

    with pytest.raises(ConnectionError):
        await service.run_pipeline("d1", "t1")
    first_chunks = [c.chunk_id for c in await repo.list_chunks("d1", "t1")]
    assert (await repo.get_stages("d1"))["embed"] == ("failed", "qdrant down")

    await service.run_pipeline("d1", "t1")

    assert parser.calls == 1
    assert [c["chunk_id"] for c in vector.upserted] == first_chunks
    assert await repo.get_stages("d1") == ALL_DONE
    saved = await repo.get("d1", "t1")
    assert saved is not None and (saved.status, saved.error_message, saved.total_pages) == ("completed", None, 1)


async def test_partial_extraction_failure_is_visible_on_the_stage(tmp_path):
    class FlakyExtractor(FakeExtractor):
        def extract(self, text, chunk_id):
            return ExtractionResult(chunk_id=chunk_id, error="429 rate limit") if "two" in text else super().extract(text, chunk_id)

    repo = InMemoryDocumentRepository()
    long_page = lambda word: " ".join([word] * 400)
    service = make_ingestion(tmp_path, repository=repo, extractor=FlakyExtractor(),
                             parser=FakeParser(pages=(long_page("one"), long_page("two"))))
    await service.accept_upload(pdf_upload(), "d1", "t1")

    await service.run_pipeline("d1", "t1")

    status, note = (await repo.get_stages("d1"))["extract"]
    total = (await repo.get("d1", "t1")).total_chunks  # type: ignore[union-attr]
    assert status == "done" and note is not None and note.startswith("extraction failed for ") and "429 rate limit" in note
    assert total > 1 and f"of {total} chunks" in note


async def test_extraction_failing_everywhere_fails_the_stage_for_a_retry(tmp_path):
    repo = InMemoryDocumentRepository()
    service = make_ingestion(tmp_path, repository=repo, extractor=FakeExtractor(error="401 bad key"))
    await service.accept_upload(pdf_upload(), "d1", "t1")

    with pytest.raises(RuntimeError, match="all 1 chunks: 401 bad key"):
        await service.run_pipeline("d1", "t1")

    assert (await repo.get_stages("d1"))["extract"][0] == "failed"
    assert (await repo.get_stages("d1"))["embed"] == ("done", None)


async def test_pipeline_for_a_deleted_document_does_nothing(tmp_path):
    parser = FakeParser()
    service = make_ingestion(tmp_path, parser=parser)
    await service.run_pipeline("gone", "t1")
    assert parser.calls == 0


async def test_document_status_lists_stages_in_order_with_the_job(tmp_path):
    service = make_ingestion(tmp_path, parser=BrokenParser())
    await service.accept_upload(pdf_upload(), "d1", "t1")
    with pytest.raises(ValueError):
        await service.run_pipeline("d1", "t1")

    status = await service.document_status("d1", "t1")

    assert status is not None and status.document.status == "failed"
    assert [(s.stage, s.status, s.error) for s in status.stages] == [
        ("parse", "failed", "not a PDF"), ("chunk", "pending", None),
        ("embed", "pending", None), ("extract", "pending", None)]
    assert status.job is not None and status.job.id == 1
    assert await service.document_status("d1", "other-tenant") is None


async def test_delete_document_goes_through_every_store(tmp_path):
    vector, graph, repo = FakeVectorIndex(), MagicMock(), InMemoryDocumentRepository()
    service = make_ingestion(tmp_path, vector, graph, repo)
    await service.accept_upload(pdf_upload(), "d1", "t1")
    assert (tmp_path / "t1" / "d1.pdf").exists()

    assert await service.delete_document("d1", "other-tenant") is False
    assert await service.delete_document("d1", "t1") is True
    assert vector.deleted == ["d1"]
    graph.delete_document_graph.assert_called_once_with("d1")
    assert not (tmp_path / "t1" / "d1.pdf").exists()
    assert await repo.get("d1", "t1") is None
    assert await service.delete_document("d1", "t1") is False


async def test_upload_filename_never_reaches_a_path(tmp_path):
    repo = InMemoryDocumentRepository()
    service = make_ingestion(tmp_path / "store", repository=repo)

    result = await service.accept_upload(UploadFile(BytesIO(b"%PDF"), filename="../../evil.pdf"), "d1", "t1")

    assert result.filename == "evil.pdf"
    assert (tmp_path / "store" / "t1" / "d1.pdf").read_bytes() == b"%PDF"
    assert not (tmp_path / "evil.pdf").exists()


async def test_deleted_during_processing_undoes_what_the_run_wrote(tmp_path):
    """Issue 12: the document disappears while Qdrant is being written"""
    repo, graph = InMemoryDocumentRepository(), MagicMock()

    class DeletingVectorIndex(FakeVectorIndex):
        def upsert_chunks(self, chunks, tenant_id):
            super().upsert_chunks(chunks, tenant_id)
            repo.documents.pop("d1")  # a DELETE request lands right now

    vector = DeletingVectorIndex()
    service = make_ingestion(tmp_path, vector, graph, repo)
    await service.accept_upload(pdf_upload(), "d1", "t1")

    await service.run_pipeline("d1", "t1")

    assert vector.deleted == ["d1"]
    graph.delete_document_graph.assert_called_once_with("d1")
    graph.build_from_extraction.assert_not_called()


async def test_chat_service_traces_its_stages_under_one_question():
    """The pipeline's stages are timed and grouped, so a 6-second question can be read.

    The telemetry a service holds is the `Telemetry` port; this checks the service actually
    opens spans, because a trace nobody emits is the easiest kind of observability to ship.
    """
    from core.telemetry import LogTelemetry

    lines: list[str] = []
    service = ChatService(FakeRetriever([chunk("c1")]), FakeLLM("answered [1]."),
                          telemetry=LogTelemetry(emit=lines.append))

    await service.answer_query("q", tenant_id="t1")

    names = [line.split()[0] for line in lines]
    assert names == ["llm", "cite-check", "answer"]        # inner stages close first
    traces = {line.split("trace=")[1].split()[0] for line in lines}
    assert len(traces) == 1
    assert "chunks=1" in lines[-1]


async def test_a_refused_question_is_still_traced():
    """Nothing retrieved is a result, not a gap in the trace."""
    from core.telemetry import LogTelemetry

    lines: list[str] = []
    service = ChatService(FakeRetriever([]), FakeLLM("never called"),
                          telemetry=LogTelemetry(emit=lines.append))

    result = await service.answer_query("q", tenant_id="t1")

    assert result.answer == NO_ANSWER
    assert len(lines) == 1 and lines[0].startswith("answer ")
    assert "refused=True" in lines[0]


# A Retriever's shape is checked above; this is the one BEHAVIOUR every implementation owes
# its callers, because `services/citation_check.py` and `evaluation/answer_metrics.py` both
# index into the context by marker. A retriever free to truncate must keep the two in step.
RETRIEVERS = [
    ("untruncated", 4000, ["c1", "c2", "c3"]),
    ("truncated", 60, ["c1", "c2"]),          # 60 tokens fits two 120-character chunks, not three
]


@pytest.mark.parametrize("name, budget, expected", RETRIEVERS, ids=lambda v: str(v))
async def test_retriever_contract_every_marker_in_the_context_names_a_prompt_chunk(
        name, budget, expected):
    """`[n]` must be the nth of `prompt_chunks`, truncating or not: the contract citation
    checking rests on. ADR-027 found this broken - markers were resolved against the ranked
    top_k while the context could hold fewer."""
    long_text = "word " * 24                                  # 120 characters = 30 tokens
    vector = FakeVectorIndex(hits=[chunk(c, 0.9, text=long_text) for c in ("c1", "c2", "c3")])
    retriever = HybridRetriever(vector, FakeGraphSearch(), PassThroughReranker(),
                                context_builder=ContextBuilder(budget), min_score=0.4)

    result = await retriever.retrieve("q", top_k=3, doc_ids=None, tenant_id="t1",
                                      use_graph=False)

    markers = [int(m) for m in re.findall(r"^\[(\d+)\] Source:", result.context, re.M)]
    assert markers == list(range(1, len(result.prompt_chunks) + 1)), "contiguous from 1"
    assert [c.chunk_id for c in result.prompt_chunks] == expected
    for marker, shown in zip(markers, result.prompt_chunks):
        body = result.context.split(f"[{marker}] Source:")[1]
        assert shown.text[:40] in body, f"[{marker}] does not hold the chunk it names"


async def test_a_marker_for_a_chunk_the_budget_dropped_is_invented_not_valid():
    """The bug this pins: `chunks` is the ranked top_k and the context may hold fewer.

    Measured 2026-12-10 — at top_k=10 the 4000-token ceiling dropped a ranked chunk on 12 of
    the 30-question set's questions. Resolving `[3]` against a chunk the model was never shown
    would report an invented citation as a valid one, and the answer-level metric would count
    that chunk as "in context".
    """
    shown, dropped = [chunk("c1"), chunk("c2")], chunk("c3")
    retrieval = Retrieval(context="[1] ..\n\n[2] ..", chunks=[*shown, dropped],
                          context_chunks=shown)

    class TruncatingRetriever:
        async def retrieve(self, query, top_k, doc_ids, tenant_id, use_graph=True):
            return retrieval

    result = await ChatService(TruncatingRetriever(),
                               FakeLLM("From the third source [3].")).answer_query(
        "q", tenant_id="t1")

    assert result.citation_report.out_of_range == [3]
    assert result.citation_report.valid == []
    assert [c.chunk_id for c in result.chunks] == ["c1", "c2"], "the chunks the model was shown"
    assert result.chunks_retrieved == 2


async def test_without_truncation_the_prompt_chunks_are_every_ranked_chunk():
    """`context_chunks=None` means "nothing was dropped", which is the ordinary case and what
    a retriever that cannot truncate returns."""
    chunks = [chunk("c1"), chunk("c2")]

    assert Retrieval(context="x", chunks=chunks).prompt_chunks == chunks
