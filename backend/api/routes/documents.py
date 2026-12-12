import uuid
from typing import Annotated

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Request

from api.quotas import UploadQuota
from core.errors import DuplicateDocument
from api.tenancy import TenantId
from core.ids import uuid7
from models.chat import DocumentUploadResponse
from models.document import DocumentMetadata, DocumentStatus
from services.ingestion_service import IngestionService
from utils.config import get_settings

router = APIRouter()

def get_ingestion_service(request: Request) -> IngestionService:
    """Shared instance built once in main.lifespan (composition root)."""
    return request.app.state.ingestion_service

Ingestion = Annotated[IngestionService, Depends(get_ingestion_service)]

@router.post("/upload", response_model=DocumentUploadResponse, status_code=202)
async def upload_document(
    file: Annotated[UploadFile, File()],
    service: Ingestion,
    # Charged before the file is validated, like auth: a request that arrives has already
    # cost the body read, and refunding would make the handler know about quotas (ADR-043).
    tenant_id: UploadQuota,
):

    # Validation --Jo sari mangti hain
    if not file.filename or not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400,detail='Only PDF files accepted')

    max_mb = get_settings().MAX_FILE_SIZE_MB
    if file.size is not None and file.size > max_mb*1024*1024:
        raise HTTPException(status_code=413, detail=f"File too large. Max {max_mb} MB")

    doc_id = str(uuid7())

    # Returns at once; the worker processes the file (GET /document/{doc_id} shows progress)
    try:
        return await service.accept_upload(file=file, doc_id=doc_id, tenant_id=tenant_id)
    except DuplicateDocument as e:
        # 409 and not a quiet 200: the caller's file was NOT stored, and saying so is the
        # difference between "you already have this" and "your new upload is being read".
        # The existing doc_id is in the body because deleting it is how you re-upload (ADR-044).
        raise HTTPException(
            status_code=409,
            detail=f"this document is already stored as {e.filename!r} (doc_id {e.doc_id}). "
                   f"DELETE /document/{e.doc_id} first to upload it again.",
            headers={"Location": f"/api/v1/document/{e.doc_id}"},
        )
    except Exception as e:
        raise HTTPException(status_code=500,detail=f"upload failed: {str(e)}")

@router.get("/documents", response_model=list[DocumentMetadata])
async def list_documents(service: Ingestion, tenant_id: TenantId):
    """List all processed documents"""
    return await service.list_documents(tenant_id)


@router.get("/document/{doc_id}", response_model=DocumentStatus)
async def document_status(doc_id: uuid.UUID, service: Ingestion, tenant_id: TenantId):
    """One document with the status and error of each ingestion stage and its latest job"""
    status = await service.document_status(str(doc_id), tenant_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return status


@router.delete("/document/{doc_id}")
async def delete_document(doc_id: uuid.UUID, service: Ingestion, tenant_id: TenantId):

    success = await service.delete_document(str(doc_id), tenant_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status":"deleted", "doc_id":str(doc_id)}
