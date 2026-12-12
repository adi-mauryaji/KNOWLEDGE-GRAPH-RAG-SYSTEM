import time
import uuid
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, HTTPException, Depends, Request

from api.quotas import ChatQuota
from services.chat_service import ChatService
from models.chat import ChatRequest, ChatResponse

router = APIRouter()

def get_chat_service(http_request: Request) -> ChatService:
    """Shared instance built once in main.lifespan (composition root)."""
    return http_request.app.state.chat_service

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, service: Annotated[ChatService, Depends(get_chat_service)],
               tenant_id: ChatQuota):
    # ChatQuota resolves the tenant AND charges it one chat request (ADR-043). It is one
    # dependency rather than two so a handler cannot charge one tenant and answer another.

    start_time = time.time()

    if not request.query.strip():
        raise HTTPException(status_code = 400, detail = "query cannot be empty")

    try:
        result = await service.answer_query(
            query=request.query, tenant_id=tenant_id, doc_ids=request.doc_ids,
            top_k=request.top_k, use_graph=request.include_graph_context,
        )
        return ChatResponse(
            answer=result.answer,
            citations=result.citations,
            query_id=str(uuid.uuid4()),
            processing_time_ms=int((time.time() - start_time) * 1000),
            sources_used=list({c.filename for c in result.citations}),
            chunks_retrieved=result.chunks_retrieved,
            retrieval_breakdown=result.retrieval_breakdown,
            # `ok` is a property, so asdict() alone would drop the one field a caller reads first.
            citation_check={**asdict(result.citation_report), "ok": result.citation_report.ok},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
