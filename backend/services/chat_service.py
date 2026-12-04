from dataclasses import dataclass

from core.ports import LLMGateway
from retrieval.hybrid_retriever import HybridRetriever
from services.citation_service import CitationService
from models.chat import Citation
from llm.prompt_templates import RAG_SYSTEM_PROMPT, RAG_USER_TEMPLATE

NO_ANSWER = "I couldn't find relevant information in the uploaded documents."


@dataclass
class ChatResult:
    answer: str
    citations: list[Citation]
    chunks_retrieved: int
    retrieval_breakdown: dict[str, int]


class ChatService:

    def __init__(self, retriever: HybridRetriever, llm: LLMGateway,
                 citation_service: CitationService | None = None):
        self.retriever = retriever
        self.llm = llm
        self.citation_service = citation_service or CitationService()

    async def answer_query(self, query: str, tenant_id: str, doc_ids: list[str] | None = None,
                           top_k: int = 5, use_graph: bool = True) -> ChatResult:

        # Step 1: Hybrid retrieval (dense + BM25 + graph, fused)
        retrieval = await self.retriever.retrieve(query=query, top_k=top_k, doc_ids=doc_ids,
                                                  tenant_id=tenant_id, use_graph=use_graph)
        if not retrieval.chunks:
            return ChatResult(NO_ANSWER, [], 0, retrieval.breakdown)

        # Step 2: Build prompt
        prompt = RAG_USER_TEMPLATE.format(context=retrieval.context, query=query)

        # Step 3: LLM call
        raw_answer = await self.llm.complete(system=RAG_SYSTEM_PROMPT, user=prompt)

        # Step 4: Extract citations from answer
        citations = self.citation_service.extract_citations(answer=raw_answer, retrieved_chunks=retrieval.chunks)
        return ChatResult(raw_answer, citations, len(retrieval.chunks), retrieval.breakdown)
