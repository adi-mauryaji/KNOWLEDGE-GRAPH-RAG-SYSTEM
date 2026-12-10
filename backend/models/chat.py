from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
from .citation import Citation

class ChatRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="User's question",
        examples=["What is the main contribution of the papers?"]
    )
    doc_ids: Optional[list[str]]= Field(
        default=None,
        description="Filter retrieval to specific document IDs.None=search all."
    )
    top_k: int =Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to retrieved"
    )
    vector_weight: float =Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Not used since rank fusion replaced weighted scores; kept so old clients still validate"
    )
    include_graph_context: bool = Field(
        default= True,
        description="Whether to use graph retrieval"
    )

class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    query_id: str
    processing_time_ms: int
    sources_used: list[str]
    chunks_retrieved: int
    timestamp: datetime = Field(default_factory=datetime.now)
    retrieval_breakdown: Optional[dict] = Field(
        default = None,
        description="How many of the returned chunks each retriever found: vector, keyword, graph"
    )
    citation_check: Optional[dict] = Field(
        default = None,
        description="Citation integrity (ADR-003 item 8). `out_of_range`: markers resolving to no "
                    "retrieved chunk, i.e. invented. `weak_support`: a citation whose chunk shares "
                    "no content word with the sentence citing it. `uncited_sentences`: claims "
                    "written without a marker. `ok` is true when out_of_range and weak_support are "
                    "both empty; coverage is not part of it, so a refusal passes. It reports - the "
                    "answer is never rewritten."
    )

class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    status: str
    chunks_created: Optional[int] = None
    entities_extracted: Optional[int] = None
    job_id: Optional[int] = None
    message: str ="Document is being processed"

