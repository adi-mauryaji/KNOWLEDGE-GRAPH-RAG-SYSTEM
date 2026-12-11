"""Answer-level metrics: ADR-003 item 9, written here rather than taken from Ragas.

The human chose no new library (2026-12-10), so the Ragas-style measures are hand-written. Two
kinds, kept apart on purpose:

`evidence_use` is deterministic and costs nothing. It asks whether the passages the golden set
names reached the answer's context, and whether the answer actually CITED them. That separates
"retrieval never found it" from "the model had it and ignored it" - the distinction ADR-022 left
open when it named LLM-level answer assembly as one of the shapes of change still untried.

`AnswerJudge` is the model-graded part: faithfulness and answer relevancy. Its bias is worth
stating plainly, because nothing in the numbers will show it: the judge is the same model family
that wrote the answer, so it is likelier to accept that answer's reasoning than an independent
grader would. These scores are a signal, not a verdict, and a drop matters more than a level.
An unparseable reply scores None and never 0.0 - a broken judge must not be recorded as an
unfaithful system.
"""
import json
import re
from dataclasses import dataclass, field

from core.ports import LLMGateway
from core.text_match import normalise
from core.llm_retry import acall_with_retry
from core.rate_limiter import RateLimiter
from evaluation.golden_set import GoldenQuestion
from models.document import RetrievedChunk
from services.citation_check import CitationReport

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


@dataclass(frozen=True)
class EvidenceUse:
    """Which expected passages reached the context, and which the answer cited."""

    total: int = 0                                  # expectations the question has
    retrieved: int = 0                              # satisfied by some chunk in the context
    cited: int = 0                                  # of those, cited by a marker in the answer
    # Of the retrieved ones, those whose DOCUMENT the answer credited - by the expected
    # passage's own marker or by another marker naming the same document. A weaker question
    # than `cited`, reported beside it and never instead of it: `cited` says the answer
    # credited the passage the golden set chose, this says it credited the right source.
    # The gap between them is the metric's own artefact, which ADR-027 found at `x08`.
    cited_documents: int = 0
    uncited: list[str] = field(default_factory=list)  # retrieved but never cited
    # The subset of `uncited` whose document the answer DID credit, named rather than counted:
    # these are the passages where the strict and the weaker standard disagree, and reading
    # them is how one tells a metric artefact from a real miss.
    misattributed_passages: list[str] = field(default_factory=list)

    @property
    def ignored(self) -> int:
        """Passages the model was handed and did not use. The interesting number."""
        return self.retrieved - self.cited

    @property
    def misattributed(self) -> int:
        """Right source, wrong passage: cited the document and not the chosen passage.

        This is the share of `ignored` that is attribution and not comprehension. A run where
        it is large is a run whose `cited` figure is measuring the golden set's choice of
        passage as much as the model.
        """
        return len(self.misattributed_passages)


def evidence_use(question: GoldenQuestion, chunks: list[RetrievedChunk],
                 report: CitationReport) -> EvidenceUse:
    """Markers are 1-based over the context's chunk order, which is how the prompt numbers them."""
    cited_markers = set(report.valid)
    retrieved = cited = cited_documents = 0
    uncited: list[str] = []
    misattributed: list[str] = []
    documents = question.expectation_documents
    for expectation, document in zip(question.relevant, documents):
        positions = [i for i, c in enumerate(chunks, start=1) if expectation.matches(c)]
        if not positions:
            continue
        retrieved += 1
        # Every marker naming the expectation's document, not only the chosen passage's.
        # `document` is a doc_id or a normalised filename (`GoldenQuestion`), and an
        # expectation that names neither has no source to credit, so it stays uncredited.
        same_document = [i for i, c in enumerate(chunks, start=1)
                         if document is not None
                         and document in (c.doc_id, normalise(c.filename))]
        if cited_markers.intersection(positions):
            cited += 1
            cited_documents += 1
        else:
            uncited.append(expectation.describe())
            if cited_markers.intersection(same_document):
                cited_documents += 1
                misattributed.append(expectation.describe())
    return EvidenceUse(total=len(question.relevant), retrieved=retrieved, cited=cited,
                       cited_documents=cited_documents, uncited=uncited,
                       misattributed_passages=misattributed)


FAITHFULNESS_SYSTEM = """You check whether an answer is supported by the context it was given.

Break the answer into its separate factual claims. For each claim, decide whether the CONTEXT
states or directly implies it. Judge only support by the context - not whether the claim is true
in the world, and not how well written the answer is. A claim the context contradicts, or says
nothing about, is not supported.

Return ONLY JSON:
{"claims": [{"claim": "<the claim, in your own words>", "supported": true|false}]}

An answer that refuses to answer, or makes no factual claim, returns {"claims": []}."""

FAITHFULNESS_USER = """CONTEXT:
{context}

ANSWER:
{answer}"""

RELEVANCY_SYSTEM = """You check whether an answer addresses the question that was asked.

Judge only that. An answer may be wrong, partial or a refusal and still be judged here on
whether it is ABOUT the question. An answer that discusses a different matter, however
correctly, does not address it.

Return ONLY JSON: {"addresses_question": true|false, "why": "<one short clause>"}"""

RELEVANCY_USER = """QUESTION:
{question}

ANSWER:
{answer}"""


def _parse_json(reply: str) -> dict | None:
    """Models fence their JSON and sometimes wrap it in prose; take the outermost object."""
    stripped = _FENCE.sub("", reply.strip())
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(stripped[start:end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class AnswerJudge:
    """Model-graded faithfulness and relevancy, paced so a free tier's rpm ceiling holds.

    The limiter must be the SAME one that paces the answers being judged: the quota is per API
    key, so pacing the judge alone leaves the real rate half again the ceiling. A 30-question
    run died at question 7 proving it. `retries` defaults to none so tests never sleep; the CLI
    passes the project's setting.
    """

    def __init__(self, llm: LLMGateway, limiter: RateLimiter | None = None,
                 retries: int = 0, retry_max_wait: float = 0.0):
        self.llm = llm
        self.limiter = limiter or RateLimiter(0)        # rpm 0 is the documented no-op limiter
        self.retries = retries
        self.retry_max_wait = retry_max_wait

    async def _ask(self, system: str, user: str) -> dict | None:
        reply = await acall_with_retry(
            lambda: self.llm.complete(system=system, user=user),
            limiter=self.limiter, retries=self.retries, max_wait=self.retry_max_wait,
            label="judge")
        return _parse_json(reply)

    async def faithfulness(self, answer: str, context: str) -> tuple[float | None, list[str]]:
        """Supported claims over claims. None when the answer makes none, or the judge fails."""
        parsed = await self._ask(FAITHFULNESS_SYSTEM,
                                 FAITHFULNESS_USER.format(context=context, answer=answer))
        if parsed is None or not isinstance(parsed.get("claims"), list):
            return None, []
        claims = [c for c in parsed["claims"] if isinstance(c, dict)]
        if not claims:
            return None, []
        unsupported = [str(c.get("claim", "")) for c in claims if not c.get("supported")]
        return (len(claims) - len(unsupported)) / len(claims), unsupported

    async def relevancy(self, question: str, answer: str) -> float | None:
        parsed = await self._ask(RELEVANCY_SYSTEM,
                                 RELEVANCY_USER.format(question=question, answer=answer))
        if parsed is None or not isinstance(parsed.get("addresses_question"), bool):
            return None
        return 1.0 if parsed["addresses_question"] else 0.0
