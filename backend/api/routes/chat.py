import json
import time
import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Depends, Request
from fastapi.responses import StreamingResponse

from api.quotas import ChatQuota
from services.chat_service import ChatService
from models.chat import ChatRequest, ChatResponse
from utils.logger import get_logger

logger = get_logger(__name__)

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
            citation_check=result.citation_report.as_payload(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def sse(event: str, payload: dict) -> str:
    """One Server-Sent Event. `json.dumps` is what makes the framing safe: a data line
    cannot contain a newline, and an answer certainly does."""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest,
                      service: Annotated[ChatService, Depends(get_chat_service)],
                      tenant_id: ChatQuota):
    """The same answer as POST /chat, as Server-Sent Events (ADR-045).

    Charged to the same `chat` budget as /chat, by the same dependency - a streaming
    endpoint that was free would be the way around the quota.

    The one thing a streaming route must get right: once the first byte is out, the status
    code is 200 forever. A provider that fails mid-answer cannot be reported as a 500, so
    the generator catches it and sends an `error` event instead. A client that only watches
    for `done` would otherwise hang on a half-finished answer and call it a timeout.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty")

    async def events():
        try:
            async for event, payload in service.stream_answer(
                    query=request.query, tenant_id=tenant_id, doc_ids=request.doc_ids,
                    top_k=request.top_k, use_graph=request.include_graph_context):
                yield sse(event, payload)
        except Exception as e:
            logger.exception("streamed answer failed after the response had started")
            yield sse("error", {"detail": f"the answer stopped early: {e}"})

    return StreamingResponse(events(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        # Proxies buffer by default, which turns a stream back into one slow response.
        "X-Accel-Buffering": "no",
    })
