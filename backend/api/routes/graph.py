import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from api.tenancy import TenantId
from core.ports import GraphSearch

router = APIRouter()


def get_graph_store(request: Request) -> GraphSearch:
    """Shared instance built once in main.lifespan (composition root)."""
    return request.app.state.graph_store


@router.get("/graph")
async def get_graph(
    store: Annotated[GraphSearch, Depends(get_graph_store)],
    tenant_id: TenantId,
    doc_id: str | None = Query(None, description="Filter by document"),
    entity_type: str | None = Query(None, description="Filter by entity type"),
    limit: int = Query(100, ge=1, le=1000, description="Max nodes to return"),
):
    """Entities and their relationships for the graph view"""
    return await asyncio.to_thread(store.subgraph, tenant_id, doc_id, entity_type, limit)
