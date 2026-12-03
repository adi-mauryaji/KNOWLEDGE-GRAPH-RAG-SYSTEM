"""Composition root (ADR-003): picks the adapters for the configured settings and
builds every service once per process. Services never construct adapters."""
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine

from db.document_repository import PostgresDocumentRepository
from db.session import create_engine, create_session_factory
from embeddings.embedder_factory import get_embedder
from graph.entity_extractor import EntityExtractor
from graph.graph_builder import GraphBuilder
from graph.graph_retriever import GraphRetriever
from ingestion.chunker import Chunker, ChunkingStrategy
from ingestion.pdf_loader import PDFLoader
from llm.llm_factory import get_llm
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import SimpleReranker
from services.chat_service import ChatService
from services.ingestion_service import IngestionService
from utils.config import Settings
from vector_store.qdrant_client import get_qdrant_client
from vector_store.vector_retriever import VectorRetriever


@dataclass(frozen=True)
class Services:
    ingestion: IngestionService
    chat: ChatService
    engine: AsyncEngine  # disposed on shutdown


def build_services(settings: Settings) -> Services:
    engine = create_engine(settings.database_url)
    repository = PostgresDocumentRepository(create_session_factory(engine))
    vector_index = VectorRetriever(get_qdrant_client(), get_embedder(), settings.COLLECTION_NAME)

    ingestion = IngestionService(
        parser=PDFLoader(),
        chunker=Chunker(
            strategy=ChunkingStrategy(settings.CHUNKING_STRATEGY),
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        ),
        vector_index=vector_index,
        extractor=EntityExtractor(),
        graph_writer=GraphBuilder(),
        repository=repository,
        upload_dir=settings.UPLOAD_DIR,
        skip_extraction=settings.SKIP_EXTRACTION,
    )
    retriever = HybridRetriever(vector_index, GraphRetriever(), SimpleReranker())
    chat = ChatService(retriever, get_llm())
    return Services(ingestion=ingestion, chat=chat, engine=engine)
