from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from api.routes import documents, chat, graph
from utils.config import get_settings
from vector_store.qdrant_client import init_qdrant
from graph.neo4j_client import init_neo4j
from services.ingestion_service import IngestionService
from services.chat_service import ChatService

settings = get_settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_qdrant()
    init_neo4j()
    # Composition root: services (and the embedder / LLM clients inside them)
    # are built once per process; routes read them from app.state
    app.state.ingestion_service = IngestionService()
    app.state.chat_service = ChatService()
    print("💚 All connections are initialized")
    yield
    print("😒 Bas itta hi kaam tha -\n  -------Shutting down .......")

app = FastAPI(
    title="Knowledge Graph Rag Assistant",
    description="Hybrid RAG system with Knowledge Graph",
    version = "1.0.0",
    lifespan=lifespan
)

# CORS - frontend aur backend ki guchu guchu ke liye
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Register routers
app.include_router(documents.router,prefix="/api/v1",tags=["Documents"])
app.include_router(chat.router,prefix="/api/v1",tags=["Chat"])
app.include_router(graph.router,prefix="/api/v1",tags=["Graph"])

@app.get("/health")
async def health_check():
    return {"status":"healthy","version":"1.0.0"}