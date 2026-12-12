"""Composition root (ADR-003): picks the adapters for the configured settings and
builds every service once per process. Services never construct adapters."""
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncEngine

from core.ports import ApiKeyStore, Reranker, Telemetry, UsageStore
from db.api_key_store import PostgresApiKeyStore
from db.usage_store import PostgresUsageStore
from db.document_repository import PostgresDocumentRepository
from db.session import create_engine, create_session_factory
from embeddings.embedder_factory import get_embedder
from jobs.procrastinate_queue import ProcrastinateJobQueue, create_queue_app
import procrastinate
from graph.extractor_factory import get_extractor
from graph.neo4j_graph_store import Neo4jGraphStore
from ingestion.chunker import Chunker, ChunkingStrategy
from ingestion.pdf_loader import PDFLoader
from llm.llm_factory import get_llm
from core.telemetry import LogTelemetry, NullTelemetry
from retrieval.citation_retriever import CitationRetriever
from retrieval.context_builder import ContextBuilder
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.reranker import PassThroughReranker
from storage.local_blob_store import LocalBlobStore
from services.chat_service import ChatService
from services.ingestion_service import IngestionService
from utils.config import Settings
from vector_store.qdrant_client import get_qdrant_client
from vector_store.vector_retriever import VectorRetriever


@dataclass(frozen=True)
class RetrievalStack:
    """The query side on its own: Qdrant + Neo4j + reranker, no Postgres, queue or LLM.
    The eval harness (evaluation/run.py) builds this and nothing else."""
    vector_index: VectorRetriever
    graph_store: Neo4jGraphStore
    reranker: Reranker
    retriever: HybridRetriever
    citations: CitationRetriever | None = None
    # The same instance the retriever traces into, so a question's stages and the service's
    # own spans land in one trace.
    telemetry: Telemetry = field(default_factory=NullTelemetry)


@dataclass(frozen=True)
class Services:
    ingestion: IngestionService
    chat: ChatService
    engine: AsyncEngine  # disposed on shutdown
    queue_app: procrastinate.App  # opened by the API or the worker process
    graph_store: Neo4jGraphStore  # graph view route
    reranker: Reranker  # the API warms it at startup; the first question would pay otherwise
    api_keys: ApiKeyStore  # resolves a request's key to its tenant (api/tenancy.py)
    usage: UsageStore  # counts a tenant's chat and upload requests (api/quotas.py)


def build_reranker(settings: Settings):
    """The Reranker port's adapter. Unknown names fail loudly rather than silently falling
    back to passthrough, which would read as "the reranker did nothing" in an eval table."""
    if settings.RERANKER == "passthrough":
        return PassThroughReranker()
    if settings.RERANKER == "cross-encoder":
        return CrossEncoderReranker(model_name=settings.RERANKER_MODEL,
                                    top_n=settings.RERANKER_TOP_N,
                                    batch_size=settings.RERANKER_BATCH_SIZE,
                                    max_length=settings.RERANKER_MAX_LENGTH)
    raise ValueError(f"unknown RERANKER {settings.RERANKER!r}: passthrough | cross-encoder")


def extraction_concurrency(settings: Settings) -> int:
    """How many chunks may be extracted at once.

    `EXTRACTION_CONCURRENCY` is a figure about an API: 5 calls in flight hide 5 network
    round-trips behind each other. A local model has no round-trip to hide and its forward
    pass is ALREADY multi-threaded (torch takes a thread per core), so running five at once
    on this laptop oversubscribes the CPU and multiplies the activation memory for no
    throughput at all. One at a time is the right number for `gliner` (ADR-042).
    """
    return settings.EXTRACTION_CONCURRENCY if settings.EXTRACTION_PROVIDER == "llm" else 1


def build_retrieval_stack(settings: Settings) -> RetrievalStack:
    """Everything a query needs, built once. Shared by build_services and the eval harness."""
    vector_index = VectorRetriever(get_qdrant_client(), get_embedder(), settings.COLLECTION_NAME)
    graph_store = Neo4jGraphStore()
    reranker = build_reranker(settings)
    telemetry = LogTelemetry() if settings.TRACING else NullTelemetry()
    citations = CitationRetriever(
        vector_index, graph_store,
        seed_documents=settings.CITATION_SEED_DOCUMENTS,
        expand_documents=settings.CITATION_EXPAND_DOCUMENTS,
        min_score=settings.CITATION_MIN_SCORE,
        chunks_per_document=settings.CITATION_CHUNKS_PER_DOCUMENT,
        scoped_keyword=settings.CITATION_SCOPED_KEYWORD,
        rrf_k=settings.RRF_K,
        max_hops=settings.CITATION_MAX_HOPS,
    ) if settings.CITATION_EXPANSION else None
    retriever = HybridRetriever(vector_index, graph_store, reranker,
                                context_builder=ContextBuilder(settings.MAX_CONTEXT_TOKENS),
                                min_score=settings.MIN_RELEVANCE_SCORE, rrf_k=settings.RRF_K,
                                weights=settings.rrf_weights, citation_retriever=citations,
                                telemetry=telemetry)
    return RetrievalStack(vector_index=vector_index, graph_store=graph_store,
                          reranker=reranker, retriever=retriever, citations=citations,
                          telemetry=telemetry)


def build_services(settings: Settings) -> Services:
    engine = create_engine(settings.database_url)
    sessions = create_session_factory(engine)
    repository = PostgresDocumentRepository(sessions)
    queue_app = create_queue_app(settings.database_url)
    stack = build_retrieval_stack(settings)

    ingestion = IngestionService(
        parser=PDFLoader(),
        chunker=Chunker(
            strategy=ChunkingStrategy(settings.CHUNKING_STRATEGY),
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        ),
        vector_index=stack.vector_index,
        extractor=get_extractor(settings),
        graph_writer=stack.graph_store,
        repository=repository,
        job_queue=ProcrastinateJobQueue(queue_app),
        blob_store=LocalBlobStore(settings.UPLOAD_DIR),
        skip_extraction=settings.SKIP_EXTRACTION,
        extraction_concurrency=extraction_concurrency(settings),
        skip_references=settings.EXTRACTION_SKIP_REFERENCES,
        reference_markers=settings.EXTRACTION_REFERENCE_MARKERS,
    )
    chat = ChatService(stack.retriever, get_llm(), telemetry=stack.telemetry)
    return Services(ingestion=ingestion, chat=chat, engine=engine, queue_app=queue_app,
                    graph_store=stack.graph_store, reranker=stack.reranker,
                    api_keys=PostgresApiKeyStore(sessions),
                    usage=PostgresUsageStore(sessions))
