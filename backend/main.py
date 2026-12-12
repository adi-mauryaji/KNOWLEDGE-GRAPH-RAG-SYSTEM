import asyncio
import contextlib

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from api.routes import documents, chat, graph
from utils.config import get_settings
from vector_store.qdrant_client import init_qdrant
from graph.neo4j_client import init_neo4j
from bootstrap import build_services
from db.session import check_schema

settings = get_settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_qdrant()
    init_neo4j()
    # Adapters and services are built once per process (bootstrap.py);
    # routes read them from app.state
    services = build_services(settings)
    await check_schema(services.engine)
    await services.queue_app.open_async()
    worker = None
    if settings.RUN_WORKER_IN_API:
        # one process for local use; set RUN_WORKER_IN_API=false and run worker.py to scale out
        worker = asyncio.create_task(services.queue_app.run_worker_async(
            additional_context={"ingestion": services.ingestion, "usage": services.usage},
            install_signal_handlers=False))
    app.state.ingestion_service = services.ingestion
    app.state.chat_service = services.chat
    app.state.graph_store = services.graph_store
    # api/tenancy.py reads this to resolve a request's key; without it a request that
    # presents one is refused with 503 rather than served as the default tenant.
    app.state.api_keys = services.api_keys
    app.state.usage = services.usage
    # The embedder is already loaded by `build_services`; the reranker loads its model on
    # first use, so without this the first question pays 2.9 s for the load, or ~20 s for
    # the download on a fresh container (measured 2026-12-12). In a thread because the load
    # is CPU-bound and blocking, and off the event loop is where blocking work belongs.
    await asyncio.to_thread(services.reranker.warm)
    print("💚 All connections are initialized")
    yield
    if worker:
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await worker
    await services.queue_app.close_async()
    await services.engine.dispose()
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