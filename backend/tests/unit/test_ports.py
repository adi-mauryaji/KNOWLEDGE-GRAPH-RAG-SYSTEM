import inspect
from io import BytesIO
from unittest.mock import MagicMock

import pytest
from fastapi import UploadFile
from llama_index.core import Document

from core import ports
from embeddings.bge_embedder import BGEEmbedder
from embeddings.gemini_embedder import GeminiEmbedder
from embeddings.openai_embedder import OpenAIEmbedder
from graph.entity_extractor import EntityExtractor
from graph.graph_builder import GraphBuilder
from graph.graph_retriever import GraphRetriever
from ingestion.chunker import Chunker, ChunkingStrategy
from ingestion.pdf_loader import PDFLoader
from llm.gemini_llm import GeminiLLM
from llm.openai_llm import OpenAILLM
from llm.prompt_templates import RAG_SYSTEM_PROMPT
from models.document import DocumentMetadata, RetrievedChunk
from models.graph import Entity, ExtractionResult, Relationship
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import SimpleReranker
from db.document_repository import PostgresDocumentRepository
from fakes import InMemoryDocumentRepository
from services.chat_service import ChatService
from services.ingestion_service import IngestionService
from vector_store.vector_retriever import VectorRetriever

ADAPTERS = [
    (ports.DocumentRepository, PostgresDocumentRepository),
    (ports.DocumentRepository, InMemoryDocumentRepository),
    (ports.LLMGateway, OpenAILLM), (ports.LLMGateway, GeminiLLM),
    (ports.Embedder, BGEEmbedder), (ports.Embedder, OpenAIEmbedder), (ports.Embedder, GeminiEmbedder),
    (ports.Parser, PDFLoader), (ports.Extractor, EntityExtractor),
    (ports.VectorIndex, VectorRetriever),
    (ports.GraphWriter, GraphBuilder), (ports.GraphSearch, GraphRetriever),
    (ports.Reranker, SimpleReranker),
]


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


def chunk(chunk_id, score, text="unrelated words", source="vector"):
    return RetrievedChunk(chunk_id=chunk_id, doc_id="d1", text=text, filename="f.pdf",
                          page_number=1, score=score, source=source)


class FakeVectorIndex:
    def __init__(self, hits=(), by_id=None):
        self.hits, self.by_id = list(hits), by_id or {}
        self.search_calls, self.upserted, self.deleted = [], [], []

    def search(self, query, top_k=5, doc_ids=None, min_score=0.5):
        self.search_calls.append((query, top_k, doc_ids))
        return [c.model_copy() for c in self.hits]

    def fetch_by_ids(self, chunk_ids):
        return [self.by_id[i].model_copy() for i in chunk_ids if i in self.by_id]

    def upsert_chunks(self, chunks):
        self.upserted.extend(chunks)

    def delete_document(self, doc_id):
        self.deleted.append(doc_id)


class FakeGraphSearch:
    def __init__(self, refs=()):
        self.refs = list(refs)

    def search(self, query, top_k=5):
        return self.refs


async def test_hybrid_retriever_keeps_weights_and_order():
    vector = FakeVectorIndex(
        hits=[chunk("c1", 0.9), chunk("c2", 0.6)],
        by_id={"c3": chunk("c3", 1.0, source="graph")},
    )
    retriever = HybridRetriever(vector, FakeGraphSearch([{"chunk_id": "c3"}]), SimpleReranker())

    context, top = await retriever.retrieve("zzz", top_k=2, doc_ids=["d1"])

    assert vector.search_calls == [("zzz", 4, ["d1"])]
    # vector 0.9×0.7, 0.6×0.7; graph 1.0×0.3×1.1 → c3 ranks last and is cut by top_k
    assert [c.chunk_id for c in top] == ["c1", "c2"]
    assert top[0].final_score == pytest.approx(0.63)
    assert "[1] Source: f.pdf" in context


class FakeRetriever:
    def __init__(self, result):
        self.result = result

    async def retrieve(self, query, top_k=5, doc_ids=None):
        return self.result


class FakeLLM:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    async def complete(self, system, user, temperature=0.1, max_tokens=1000):
        self.calls.append((system, user))
        return self.answer


async def test_chat_service_without_chunks_skips_the_llm():
    llm = FakeLLM("unused")
    answer, citations = await ChatService(FakeRetriever(("", [])), llm).answer_query("q")

    assert answer == "I couldn't find relevant information in the uploaded documents."
    assert citations == [] and llm.calls == []


async def test_chat_service_cites_retrieved_chunks():
    llm = FakeLLM("BERT came from Google [1].")
    service = ChatService(FakeRetriever(("[1] ctx", [chunk("c1", 0.9)])), llm)

    answer, citations = await service.answer_query("Who made BERT?")

    assert answer == "BERT came from Google [1]."
    assert llm.calls[0][0] == RAG_SYSTEM_PROMPT
    assert [c.chunk_id for c in citations] == ["c1"]


def test_vector_index_deletes_one_document():
    client = MagicMock()
    VectorRetriever(client, embedder=None, collection="col").delete_document("d1")

    kwargs = client.delete.call_args.kwargs
    assert kwargs["collection_name"] == "col"
    condition = kwargs["points_selector"].must[0]
    assert (condition.key, condition.match.value) == ("doc_id", "d1")


class FakeParser:
    def load(self, file_path, doc_id):
        return [Document(text="BERT was created by Google. It uses transformers.",
                         metadata={"page_label": "1"})]

    def compute_hash(self, file_path):
        return "hash"


class FakeExtractor:
    def extract(self, text, chunk_id):
        return ExtractionResult(
            chunk_id=chunk_id,
            entities=[Entity(name="BERT", type="Technology"), Entity(name="Google", type="Organization")],
            relationships=[Relationship(source="BERT", target="Google", type="CREATED_BY")],
        )


def make_ingestion(tmp_path, vector=None, graph=None, repository=None, parser=None, skip_extraction=False):
    return IngestionService(
        parser=parser or FakeParser(),
        chunker=Chunker(strategy=ChunkingStrategy("recursive"), chunk_size=512, chunk_overlap=50),
        vector_index=vector or FakeVectorIndex(),
        extractor=FakeExtractor(),
        graph_writer=graph or MagicMock(),
        repository=repository or InMemoryDocumentRepository(),
        upload_dir=str(tmp_path),
        skip_extraction=skip_extraction,
    )


def pdf_upload():
    return UploadFile(BytesIO(b"%PDF"), filename="a.pdf")


async def test_ingestion_pipeline_runs_through_the_ports(tmp_path):
    vector, graph, repo = FakeVectorIndex(), MagicMock(), InMemoryDocumentRepository()
    service = make_ingestion(tmp_path, vector, graph, repo)

    result = await service.process_document(pdf_upload(), "d1", "t1")

    assert (tmp_path / "d1_a.pdf").read_bytes() == b"%PDF"
    assert result.status == "completed" and result.chunks_created == 1 and result.entities_extracted == 2
    assert vector.upserted[0]["doc_id"] == "d1" and vector.upserted[0]["page_number"] == 1
    graph.build_from_extraction.assert_called_once()
    saved = await repo.get("d1", "t1")
    assert saved is not None and saved.status == "completed" and saved.processed_at is not None
    assert (saved.file_hash, saved.total_chunks, saved.relationships_extracted) == ("hash", 1, 1)
    assert [c.chunk_id for c in await repo.list_chunks("d1", "t1")] == [vector.upserted[0]["chunk_id"]]
    assert await repo.get_stages("d1") == {s: ("done", None) for s in ("parse", "chunk", "embed", "extract")}


async def test_skip_extraction_leaves_the_graph_alone(tmp_path):
    graph, repo = MagicMock(), InMemoryDocumentRepository()
    service = make_ingestion(tmp_path, graph=graph, repository=repo, skip_extraction=True)

    result = await service.process_document(pdf_upload(), "d1", "t1")

    assert result.entities_extracted == 0
    graph.build_from_extraction.assert_not_called()
    assert (await repo.get_stages("d1"))["extract"] == ("skipped", None)


class BrokenParser(FakeParser):
    def load(self, file_path, doc_id):
        raise ValueError("not a PDF")


async def test_failed_stage_is_recorded_with_its_error(tmp_path):
    vector, repo = FakeVectorIndex(), InMemoryDocumentRepository()
    service = make_ingestion(tmp_path, vector, repository=repo, parser=BrokenParser())

    with pytest.raises(ValueError):
        await service.process_document(pdf_upload(), "d1", "t1")

    saved = await repo.get("d1", "t1")
    assert saved is not None and (saved.status, saved.error_message) == ("failed", "not a PDF")
    assert await repo.get_stages("d1") == {"parse": ("failed", "not a PDF"), "chunk": ("pending", None),
                                           "embed": ("pending", None), "extract": ("pending", None)}
    assert vector.upserted == []


async def test_delete_document_goes_through_every_store(tmp_path):
    vector, graph, repo = FakeVectorIndex(), MagicMock(), InMemoryDocumentRepository()
    service = make_ingestion(tmp_path, vector, graph, repo)
    await repo.add(DocumentMetadata(doc_id="d1", filename="a.pdf", file_hash="h",
                                    file_size_bytes=1, total_pages=1), "t1")

    assert await service.delete_document("d1", "other-tenant") is False
    assert await service.delete_document("d1", "t1") is True
    assert vector.deleted == ["d1"]
    graph.delete_document_graph.assert_called_once_with("d1")
    assert await repo.get("d1", "t1") is None
    assert await service.delete_document("d1", "t1") is False
