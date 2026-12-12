from dataclasses import dataclass, field
from typing import AsyncIterator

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

    async def stream_answer(self, query: str, tenant_id: str, doc_ids: list[str] | None = None,
                            top_k: int = 5, use_graph: bool = True
                            ) -> AsyncIterator[tuple[str, dict]]:
        """The same answer as `answer_query`, as `(event, payload)` pairs (ADR-045).

        Only step 3 differs - the LLM is streamed instead of awaited - so retrieval, the
        citation extraction and the citation check are the same code reaching the same
        verdict. If they ever diverge, the streamed answer and the awaited one would carry
        different citations for one question, which no test outside this method would catch.

        The event order is the point. `sources` is emitted BEFORE the first token, because
        that is what streaming actually buys a RAG client: the passages are known the moment
        retrieval returns, while the answer takes seconds. `citations` can only come last -
        a marker `[n]` is not resolvable until the text that holds it is complete.

        No SSE here, and no `data:` framing: that is the route's business. This yields
        plain pairs so the same stream can be driven by a test, a CLI or a websocket.
        """
        with self.telemetry.span("answer-stream", top_k=top_k) as whole:
            retrieval = await self.retriever.retrieve(query=query, top_k=top_k, doc_ids=doc_ids,
                                                      tenant_id=tenant_id, use_graph=use_graph)
            if not retrieval.chunks:
                whole.set(chunks=0, refused=True)
                yield "sources", {"chunks_retrieved": 0, "retrieval_breakdown": retrieval.breakdown,
                                  "sources": []}
                yield "delta", {"text": NO_ANSWER}
                yield "done", {"answer": NO_ANSWER, "citations": [],
                               "citation_check": CitationReport().as_payload()}
                return

            shown = retrieval.prompt_chunks
            yield "sources", {
                "chunks_retrieved": len(shown),
                "retrieval_breakdown": retrieval.breakdown,
                # In prompt order, so the client can label them [1], [2], ... as the model was.
                "sources": [{"n": n, "chunk_id": c.chunk_id, "filename": c.filename,
                             "page_number": c.page_number} for n, c in enumerate(shown, 1)],
            }

            prompt = RAG_USER_TEMPLATE.format(context=retrieval.context, query=query)
            pieces: list[str] = []
            with self.telemetry.span("llm-stream", context_chars=len(retrieval.context)) as span:
                async for piece in self.llm.stream(system=RAG_SYSTEM_PROMPT, user=prompt):
                    pieces.append(piece)
                    yield "delta", {"text": piece}
                span.set(pieces=len(pieces))

            raw_answer = "".join(pieces)
            citations = self.citation_service.extract_citations(answer=raw_answer,
                                                                retrieved_chunks=shown)
            with self.telemetry.span("cite-check") as span:
                report = self.citation_checker.check(answer=raw_answer, retrieved_chunks=shown)
                span.set(markers=len(report.markers), ok=report.ok)
            whole.set(chunks=len(shown), dropped=len(retrieval.chunks) - len(shown),
                      cited=len(report.valid))
            yield "done", {
                # The whole text as well as the deltas: a client that dropped a frame, or
                # one that only wants the final answer, must not have to reassemble it.
                "answer": raw_answer,
                "citations": [c.model_dump() for c in citations],
                "citation_check": report.as_payload(),
            }
