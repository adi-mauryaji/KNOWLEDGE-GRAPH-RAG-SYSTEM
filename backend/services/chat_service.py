from dataclasses import dataclass, field

from core.ports import LLMGateway, Retriever, Telemetry
from core.telemetry import NullTelemetry
from services.citation_check import CitationChecker, CitationReport
from services.citation_service import CitationService
from models.chat import Citation
from models.document import RetrievedChunk
from llm.prompt_templates import RAG_SYSTEM_PROMPT, RAG_USER_TEMPLATE

NO_ANSWER = "I couldn't find relevant information in the uploaded documents."


@dataclass
class ChatResult:
    answer: str
    citations: list[Citation]
    chunks_retrieved: int
    retrieval_breakdown: dict[str, int]
    # ADR-003's pipeline ends `LLM -> citation check`. Separate from `citations`, which only
    # resolves the markers that happen to land on a chunk: the report also names the ones that
    # do not, and those used to vanish.
    citation_report: CitationReport = field(default_factory=CitationReport)
    # Exactly what the model read. The answer-level judge grades against it, and re-running
    # retrieval to rebuild it would grade a different context than the one that was answered.
    context: str = ""
    # In prompt order, because marker `[n]` means the nth of these.
    chunks: list[RetrievedChunk] = field(default_factory=list)


class ChatService:

    def __init__(self, retriever: Retriever, llm: LLMGateway,
                 citation_service: CitationService | None = None,
                 citation_checker: CitationChecker | None = None,
                 telemetry: Telemetry | None = None):
        self.retriever = retriever
        self.llm = llm
        self.citation_service = citation_service or CitationService()
        self.citation_checker = citation_checker or CitationChecker()
        self.telemetry = telemetry or NullTelemetry()

    async def answer_query(self, query: str, tenant_id: str, doc_ids: list[str] | None = None,
                           top_k: int = 5, use_graph: bool = True) -> ChatResult:

        # The outer span: every stage below belongs to this question's trace.
        with self.telemetry.span("answer", top_k=top_k) as whole:
            # Step 1: Hybrid retrieval (dense + BM25 + graph, fused)
            retrieval = await self.retriever.retrieve(query=query, top_k=top_k, doc_ids=doc_ids,
                                                      tenant_id=tenant_id, use_graph=use_graph)
            if not retrieval.chunks:
                whole.set(chunks=0, refused=True)
                return ChatResult(NO_ANSWER, [], 0, retrieval.breakdown)

            # Step 2: Build prompt
            prompt = RAG_USER_TEMPLATE.format(context=retrieval.context, query=query)

            # Step 3: LLM call
            with self.telemetry.span("llm", context_chars=len(retrieval.context)):
                raw_answer = await self.llm.complete(system=RAG_SYSTEM_PROMPT, user=prompt)

            # Step 4: Extract citations from answer. `prompt_chunks`, not `chunks`: the
            # context's budget can drop a ranked chunk, and resolving `[10]` against a chunk
            # the model never saw would invent a citation instead of catching one.
            shown = retrieval.prompt_chunks
            citations = self.citation_service.extract_citations(answer=raw_answer, retrieved_chunks=shown)

            # Step 5: Check them. This reports and does not rewrite the answer - the model's text is
            # what it said, and silently editing it would hide the failure the check exists to show.
            with self.telemetry.span("cite-check") as span:
                report = self.citation_checker.check(answer=raw_answer, retrieved_chunks=shown)
                span.set(markers=len(report.markers), ok=report.ok)
            whole.set(chunks=len(shown), dropped=len(retrieval.chunks) - len(shown),
                      cited=len(report.valid))
            return ChatResult(raw_answer, citations, len(shown), retrieval.breakdown,
                              report, retrieval.context, shown)
