from pydantic import BaseModel, Field
from typing import Optional, Literal 
from datetime import datetime, timezone
from core.ids import uuid7

class DocumentMetadata(BaseModel):
    """YE STORE HOGA postgreSQL me YA KISI ME BHI JISME HUMEIN STORE KARNA HAI"""
    doc_id: str = Field(default_factory=lambda:str(uuid7()))
    filename: str
    file_hash: str                          #MD5 for duplicate detection-> mtlb yeh humein ye batayega ki file duplicate hai ya nahi
    file_size_bytes: int
    total_pages: int
    total_chunks: int=0
    entities_extracted: int = 0
    relationships_extracted: int = 0
    status: Literal["processing", "completed", "failed"] = "processing"
    error_message: Optional[str] = None
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    processed_at: Optional[datetime] = None

class Chunk(BaseModel):
        """YE HOGA CHUNK KA MODEL JISME HUMEIN CHUNK KA DATA STORE KARNA HAI"""
        chunk_id: str = Field(default_factory=lambda:str(uuid7()))
        doc_id: str
        text: str
        page_number: int = 0
        chunk_index: int = 0
        chunk_total: int = 0
        filename: str
        token_count: Optional[int] = None

class StageStatus(BaseModel):
    stage: str
    status: str  # pending | running | done | failed | skipped (CHECK in Postgres)
    error: Optional[str] = None

class JobInfo(BaseModel):
    id: int
    status: str
    attempts: int

class DocumentStatus(BaseModel):
    """A document with the status of each ingestion stage and its latest job"""
    document: DocumentMetadata
    stages: list[StageStatus]
    job: Optional[JobInfo] = None

class RetrievedChunk(BaseModel):
    """YE HOGA RETRIEVED CHUNK KA MODEL JISME HUMEIN RETRIEVED CHUNK KA DATA STORE KARNA HAI"""
    chunk_id: str
    doc_id: str
    text: str
    filename: str
    page_number: int = 0
    score: float
    final_score: float = 0.0
    source: Literal["vector", "keyword", "graph", "citation", "hybrid"] = "vector"
    # "citation": found by the citation expansion alone (ADR-018). It was missing until 2026-12-11, and
    # `model_copy(update=...)` does not validate, so the pipeline produced a value the
    # model rejected and only `Citation`'s own constructor raised.

    def to_context_line(self, index: int) -> str:
        """YE HOGA CONTEXT LINE KA FUNCTION JISME HUMEIN CONTEXT LINE KA DATA STORE KARNA HAI"""
        return (
             f"[{index}] Source: {self.filename} | Page: {self.page_number} | Score: {self.score:.3f}\n"
                f"{self.text}"
        )

