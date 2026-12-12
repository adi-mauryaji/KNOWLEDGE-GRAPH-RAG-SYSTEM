from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import bootstrap
from graph import entity_extractor
from graph.entity_extractor import EntityExtractor
from graph.extractor_factory import get_extractor
from graph.gliner_extractor import GLiNERExtractor
from db.document_repository import PostgresDocumentRepository
from jobs.procrastinate_queue import INGEST_TASK, ProcrastinateJobQueue, create_queue_app
from embeddings import embedder_factory
from api.routes.documents import get_ingestion_service
from api.routes.chat import get_chat_service
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import PassThroughReranker
from utils.config import Settings


class TestEmbedderFactory:

    def setup_method(self):
        embedder_factory._default_embedder.cache_clear()

    def teardown_method(self):
        embedder_factory._default_embedder.cache_clear()

    def test_default_embedder_is_built_once(self):
        """Every caller shares one embedder, so a local model loads once per process"""
        fake_settings = SimpleNamespace(EMBEDDING_PROVIDER="bge", BGE_MODEL_NAME="test-model")
        with patch.object(embedder_factory, "BGEEmbedder") as bge, \
             patch.object(embedder_factory, "get_settings", return_value=fake_settings):
            first = embedder_factory.get_embedder()
            second = embedder_factory.get_embedder()

        assert first is second
        bge.assert_called_once_with("test-model")

    def test_explicit_settings_build_a_new_embedder(self):
        fake_settings = SimpleNamespace(EMBEDDING_PROVIDER="bge", BGE_MODEL_NAME="test-model")
        with patch.object(embedder_factory, "BGEEmbedder") as bge:
            embedder_factory.get_embedder(fake_settings)
            embedder_factory.get_embedder(fake_settings)

        assert bge.call_count == 2


def test_route_dependencies_return_shared_services():
    """Routes read the services built once in main.lifespan, never build their own"""
    ingestion, chat = object(), object()
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        ingestion_service=ingestion, chat_service=chat,
    )))

    assert get_ingestion_service(request) is ingestion
    assert get_chat_service(request) is chat


def test_build_services_wires_one_set_of_adapters():
    settings = Settings(_env_file=None, COLLECTION_NAME="col", UPLOAD_DIR="up", SKIP_EXTRACTION=True)
    with patch.object(bootstrap, "get_qdrant_client") as qdrant, \
         patch.object(bootstrap, "get_embedder") as embedder, \
         patch.object(bootstrap, "get_llm") as llm, \
         patch.object(bootstrap, "get_extractor"):
        services = bootstrap.build_services(settings)

    # ChatService holds the `Retriever` PORT, so the concrete retriever is named here before
    # the wiring is read off it - this test's whole job is what the root built, not the seam.
    retriever = services.chat.retriever
    assert isinstance(retriever, HybridRetriever)
    vector_index = services.ingestion.vector_index
    assert vector_index is retriever.vector_index
    assert vector_index.client is qdrant.return_value
    assert vector_index.embedder is embedder.return_value
    assert vector_index.collection == "col"
    assert services.chat.llm is llm.return_value
    # one telemetry, so a question's retrieval stages and its LLM call share a trace
    assert services.chat.telemetry is retriever.telemetry
    assert services.ingestion.skip_extraction is True
    assert services.ingestion.blob_store.root == Path("up").resolve()
    assert isinstance(services.ingestion.repository, PostgresDocumentRepository)
    assert services.engine.url == settings.database_url
    assert isinstance(services.ingestion.job_queue, ProcrastinateJobQueue)
    assert services.ingestion.job_queue.app is services.queue_app
    assert INGEST_TASK in services.queue_app.tasks
    # provider-aware since ADR-042: the default extractor is local, and one local
    # forward pass already uses every core
    assert services.ingestion.extraction_concurrency == bootstrap.extraction_concurrency(settings)
    # one graph store serves ingestion (writes), chat (search) and the graph view
    assert services.graph_store is services.ingestion.graph_writer is retriever.graph_search
    assert (retriever.min_score, retriever.rrf_k) == (
        settings.MIN_RELEVANCE_SCORE, settings.RRF_K)
    # weights are real now (issue 9); both derived lists are down-weighted by measurement -
    # the graph by ADR-013, the citation list because at 1.0 it cost recall@1 and MRR for the
    # same one connection it buys at 0.25
    assert retriever.weights == {"vector": 1.0, "keyword": 1.0, "graph": 0.1,
                                               "citation": 0.25}
    weighted = settings.model_copy(update={"RRF_WEIGHT_GRAPH": 0.3, "RRF_WEIGHT_CITATION": 0.5})
    assert weighted.rrf_weights == {"vector": 1.0, "keyword": 1.0, "graph": 0.3, "citation": 0.5}
    # the citation expansion shares the one vector index and the one graph store
    citations = retriever.citation_retriever
    assert citations is not None
    assert citations.vector_index is vector_index and citations.citations is services.graph_store
    assert (citations.seed_documents, citations.expand_documents) == (
        settings.CITATION_SEED_DOCUMENTS, settings.CITATION_EXPAND_DOCUMENTS)

    off = settings.model_copy(update={"CITATION_EXPANSION": False})
    with patch.object(bootstrap, "get_qdrant_client"), patch.object(bootstrap, "get_embedder"):
        assert bootstrap.build_retrieval_stack(off).retriever.citation_retriever is None


def _settings(**overrides) -> Settings:
    """pydantic-settings takes `_env_file` at runtime but does not declare it, so the call is
    typed as an error; it is contained here instead of repeated per test."""
    return Settings(_env_file=None, COLLECTION_NAME="col", UPLOAD_DIR="up", **overrides)  # type: ignore[call-arg]


def test_the_reranker_is_chosen_by_configuration_and_unknown_names_fail_loudly():
    """The default is the cross-encoder since the human chose it (ADR-019), so a typo in
    RERANKER must not quietly fall back to passthrough - that would read as "the reranker
    did nothing" in an eval table, which is the one reading that must never be wrong.

    `top_n` is pinned because it is a decided value, not an implementation detail: 20 from
    ADR-019, raised to 40 on 2026-12-09 once ADR-021 measured that at 20 the model reads only
    9 of the 17 expected passages the pool holds, and at 40 it reads 15.
    """
    settings = _settings()
    reranker = bootstrap.build_reranker(settings)
    assert isinstance(reranker, CrossEncoderReranker)
    assert reranker.top_n == 40

    passthrough = settings.model_copy(update={"RERANKER": "passthrough"})
    assert isinstance(bootstrap.build_reranker(passthrough), PassThroughReranker)

    with pytest.raises(ValueError, match="unknown RERANKER"):
        bootstrap.build_reranker(settings.model_copy(update={"RERANKER": "crossencoder"}))


def test_building_the_stack_does_not_load_the_reranker_model():
    """Cold start is ~45 s and must happen on the first query, not at import or wiring."""
    with patch.object(bootstrap, "get_qdrant_client"), patch.object(bootstrap, "get_embedder"):
        reranker = bootstrap.build_retrieval_stack(_settings()).reranker
    assert isinstance(reranker, CrossEncoderReranker)
    assert reranker._model is None


def test_each_queue_app_registers_its_own_tasks():
    """Regression: a shared Blueprint renamed the tasks of a second app to kgrag:kgrag:..."""
    url = Settings(_env_file=None).database_url
    first, second = create_queue_app(url), create_queue_app(url)
    for app in (first, second):
        assert {INGEST_TASK, "kgrag:retry_stalled_jobs"} <= set(app.tasks)
        assert app.tasks[INGEST_TASK].name == INGEST_TASK
    assert first.tasks[INGEST_TASK] is not second.tasks[INGEST_TASK]


class TestExtractorFactory:
    """Which extractor a run gets is a settings question now, and a wrong name must not
    quietly become "this corpus has no entities" (ADR-042)."""

    # `model_construct` and not `Settings(...)`: it fills the defaults without reading the
    # environment, and the settings the factory reads are then the file's, not the laptop's.
    def test_gliner_provider_builds_the_local_extractor_without_loading_it(self):
        extractor = get_extractor(Settings.model_construct(EXTRACTION_PROVIDER="gliner",
                                                           GLINER_MODEL="fake/model",
                                                           GLINER_THRESHOLD=0.42))

        assert isinstance(extractor, GLiNERExtractor)
        assert (extractor.model_name, extractor.threshold) == ("fake/model", 0.42)
        # 843 MB of weights must not load just because the composition root ran
        assert extractor._model is None

    def test_llm_provider_builds_the_api_extractor(self):
        with patch.object(entity_extractor, "OpenAI"):
            extractor = get_extractor(Settings.model_construct(EXTRACTION_PROVIDER="llm"))
        assert isinstance(extractor, EntityExtractor)

    def test_an_unknown_provider_fails_loudly(self):
        """A silent fallback here reads downstream as "this corpus has no entities"."""
        with pytest.raises(ValueError, match="EXTRACTION_PROVIDER"):
            get_extractor(Settings.model_construct(EXTRACTION_PROVIDER="spacy"))


class TestExtractionConcurrency:
    """`EXTRACTION_CONCURRENCY` is a figure about hiding network round-trips; a local model
    has none to hide and is already multi-threaded (ADR-042)."""

    def test_the_api_extractor_keeps_the_configured_concurrency(self):
        settings = Settings.model_construct(EXTRACTION_PROVIDER="llm", EXTRACTION_CONCURRENCY=5)
        assert bootstrap.extraction_concurrency(settings) == 5

    def test_the_local_extractor_runs_one_chunk_at_a_time(self):
        settings = Settings.model_construct(EXTRACTION_PROVIDER="gliner", EXTRACTION_CONCURRENCY=5)
        assert bootstrap.extraction_concurrency(settings) == 1
