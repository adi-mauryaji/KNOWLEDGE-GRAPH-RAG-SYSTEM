"""Standalone ingestion worker: `python worker.py` from backend/.

Needed only when the API runs with RUN_WORKER_IN_API=false, e.g. to run
several workers or keep heavy ingestion off the API process (ADR-003)."""
import asyncio

from bootstrap import build_services
from db.session import check_schema
from graph.neo4j_client import init_neo4j
from utils.config import get_settings
from vector_store.qdrant_client import init_qdrant


async def main() -> None:
    settings = get_settings()
    await init_qdrant()
    init_neo4j()
    services = build_services(settings)
    await check_schema(services.engine)
    async with services.queue_app.open_async():
        await services.queue_app.run_worker_async(additional_context={"ingestion": services.ingestion, "usage": services.usage})
    await services.engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
