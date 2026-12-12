"""Answer-level metrics: ADR-003 item 9, hand-written rather than Ragas (human's call, 2026-12-10).

Two kinds deliberately kept apart. `evidence_use` is deterministic and free: it says whether the
passages the golden set names reached the answer's context and whether the answer actually CITED
them, which separates "retrieval missed it" from "the model ignored it". `AnswerJudge` is the
model-graded part, and every test here drives it with a fake so the suite stays at zero rupees.
"""
import pytest

from evaluation.answer_metrics import AnswerJudge, evidence_use
from evaluation.golden_set import GoldenQuestion
from fakes import chunk
from services.citation_check import CitationChecker


def question(**kw) -> GoldenQuestion:
    base = dict(id="q1", question="What is it?",
                relevant=[{"filename": "f.pdf", "must_contain": ["alpha"]},
                          {"filename": "f.pdf", "must_contain": ["beta"]}])
    return GoldenQuestion(**{**base, **kw})


def report_for(answer: str, chunks: list):
    return CitationChecker().check(answer, chunks)


class TestEvidenceUse:

    def test_an_expectation_that_is_retrieved_and_cited_counts_as_cited(self):
        chunks = [chunk("c1", text="alpha here"), chunk("c2", text="beta here")]
        answer = "Alpha matters [1] and beta matters [2]."

        use = evidence_use(question(), chunks, report_for(answer, chunks))

        assert (use.total, use.retrieved, use.cited) == (2, 2, 2)
        assert use.uncited == []

    def test_crediting_another_chunk_of_the_right_document_is_cited_at_document_level(self):
        """ADR-027's `x08`: the answer is right, and the marker it carries is a near-duplicate.

        The golden set names ONE passage as the evidence for a claim. When the context holds
        several passages of the same document that say the same thing, the model may credit a
        different one, and the strict rule reports that as ignored - which reads as a model
        failure when it is a metric artefact. So the document-level figure is reported BESIDE
        the strict one, never instead of it: it answers a weaker question (did the answer
        credit the right SOURCE?), and both are needed to tell those two cases apart.
        """
        chunks = [chunk("c1", text="the same finding, worded differently"),
                  chunk("c2", text="alpha here"), chunk("c3", text="beta here")]
        answer = "The finding holds [1] and beta matters [3]."

        use = evidence_use(question(), chunks, report_for(answer, chunks))

        assert (use.total, use.retrieved, use.cited) == (2, 2, 1), "alpha's own marker is absent"
        assert use.cited_documents == 2, "both passages' document WAS credited"
        assert use.uncited == ['f.pdf · "alpha"']
        # Named, not just counted: this list is how a reader tells an artefact from a miss,
        # and it holds only the passages where the two standards DISAGREE.
        assert use.misattributed_passages == ['f.pdf · "alpha"']
        assert use.misattributed == 1

    def test_a_marker_naming_a_different_document_is_not_credit_at_either_level(self):
        """The loosening has to stop somewhere, or it becomes "the answer cited something"."""
        q = question(relevant=[{"filename": "wanted.pdf", "must_contain": ["alpha"]}])
        chunks = [chunk("c1", text="alpha here").model_copy(update={"filename": "wanted.pdf"}),
                  chunk("c2", text="unrelated").model_copy(update={"filename": "other.pdf"})]
        answer = "Something else entirely [2]."

        use = evidence_use(q, chunks, report_for(answer, chunks))

        assert (use.retrieved, use.cited, use.cited_documents) == (1, 0, 0)

    def test_document_identity_uses_doc_id_when_the_expectation_names_one(self):
        """`q16` names a raw doc_id, and doc_id beats filename because it is exact."""
        q = question(relevant=[{"doc_id": "d1", "must_contain": ["alpha"]}])
        chunks = [chunk("c1", text="alpha here"), chunk("c2", text="same thing, reworded")]
        answer = "Reworded [2]."

        use = evidence_use(q, chunks, report_for(answer, chunks))

        assert (use.retrieved, use.cited, use.cited_documents) == (1, 0, 1)

    def test_an_expectation_naming_no_document_cannot_be_credited_at_document_level(self):
        """`q17-control-unanswerable` names no file: there is no source to credit."""
        q = question(relevant=[{"must_contain": ["alpha"]}])
        chunks = [chunk("c1", text="alpha here"), chunk("c2", text="other")]

        use = evidence_use(q, chunks, report_for("Other [2].", chunks))

        assert (use.retrieved, use.cited, use.cited_documents) == (1, 0, 0)

    def test_an_expectation_in_the_context_but_not_cited_is_named(self):
        """The case worth separating: retrieval did its job and the model ignored the passage."""
        chunks = [chunk("c1", text="alpha here"), chunk("c2", text="beta here")]
        answer = "Alpha matters [1]."

        use = evidence_use(question(), chunks, report_for(answer, chunks))

        assert (use.total, use.retrieved, use.cited) == (2, 2, 1)
        assert len(use.uncited) == 1 and "beta" in use.uncited[0]

    def test_an_expectation_absent_from_the_context_is_not_counted_as_retrieved(self):
        chunks = [chunk("c1", text="alpha here")]
        answer = "Alpha matters [1]."

        use = evidence_use(question(), chunks, report_for(answer, chunks))

        assert (use.total, use.retrieved, use.cited) == (2, 1, 1)


class FakeJudgeLLM:
    def __init__(self, *replies: str):
        self.replies, self.calls = list(replies), []

    async def complete(self, system: str, user: str, temperature: float = 0.1, max_tokens: int = 1000) -> str:
        self.calls.append((system, user))
        return self.replies.pop(0)

    async def stream(self, system: str, user: str, temperature: float = 0.1,
                     max_tokens: int = 1000):
        """The judge never streams, but `LLMGateway` carries `stream` since ADR-045 and a
        fake that satisfies only half a port is a fake that can pass for one it is not.
        Yields the same reply `complete` would, in one piece."""
        yield await self.complete(system, user, temperature, max_tokens)


class TestAnswerJudge:

    async def test_faithfulness_is_supported_claims_over_claims(self):
        llm = FakeJudgeLLM('{"claims": [{"claim": "a", "supported": true},'
                           ' {"claim": "b", "supported": false},'
                           ' {"claim": "c", "supported": true}]}')

        score, unsupported = await AnswerJudge(llm).faithfulness("answer", "context")

        assert score == pytest.approx(2 / 3)
        assert unsupported == ["b"]

    async def test_a_fenced_reply_is_still_parsed(self):
        """Models wrap JSON in ```json fences; that must not read as a faithfulness failure."""
        llm = FakeJudgeLLM('```json\n{"claims": [{"claim": "a", "supported": true}]}\n```')

        score, unsupported = await AnswerJudge(llm).faithfulness("answer", "context")

        assert (score, unsupported) == (1.0, [])

    async def test_an_unparseable_reply_scores_None_and_never_zero(self):
        """A broken judge must not be recorded as an unfaithful system."""
        llm = FakeJudgeLLM("I think it is mostly fine, honestly")

        score, unsupported = await AnswerJudge(llm).faithfulness("answer", "context")

        assert score is None
        assert unsupported == []

    async def test_an_answer_with_no_claims_scores_None(self):
        """A refusal makes no claims, so faithfulness has no denominator."""
        llm = FakeJudgeLLM('{"claims": []}')

        score, _ = await AnswerJudge(llm).faithfulness("I cannot answer.", "context")

        assert score is None

    async def test_relevancy_reads_the_judges_verdict(self):
        llm = FakeJudgeLLM('{"addresses_question": true, "why": "it answers directly"}')

        assert await AnswerJudge(llm).relevancy("q", "a") == 1.0

    async def test_relevancy_is_None_when_the_judge_is_unparseable(self):
        llm = FakeJudgeLLM("no idea")

        assert await AnswerJudge(llm).relevancy("q", "a") is None


class TestSummary:
    """`summarise` micro-averages over expectations, so a three-passage question weighs three."""

    def _result(self, qid, total, retrieved, cited, **kw):
        from evaluation.answer_metrics import EvidenceUse
        from evaluation.answer_run import QuestionResult
        base = dict(question_id=qid, spans_documents=2, refused=False, elapsed_ms=100.0,
                    evidence=EvidenceUse(total=total, retrieved=retrieved, cited=cited),
                    citation_ok=True, out_of_range=[], weak_support=[], uncited_sentences=0)
        return QuestionResult(**{**base, **kw})

    def test_rates_are_micro_averaged_over_expectations(self):
        from evaluation.answer_run import summarise
        results = [self._result("a", total=3, retrieved=3, cited=3),
                   self._result("b", total=1, retrieved=1, cited=0)]

        s = summarise(results)

        assert (s["expectations"], s["in_context"], s["cited"]) == (4, 4, 3)
        assert s["cited_of_expected"] == pytest.approx(3 / 4)
        assert s["ignored_in_context"] == 1

    def test_a_passage_never_retrieved_does_not_count_against_the_model(self):
        """`cited_of_in_context` is the model's share; `cited_of_expected` includes retrieval's."""
        from evaluation.answer_run import summarise
        results = [self._result("a", total=2, retrieved=1, cited=1)]

        s = summarise(results)

        assert s["cited_of_in_context"] == 1.0
        assert s["cited_of_expected"] == 0.5
        assert s["ignored_in_context"] == 0

    def test_unjudged_questions_are_counted_not_averaged_as_zero(self):
        from evaluation.answer_run import summarise
        results = [self._result("a", 1, 1, 1, faithfulness=0.8),
                   self._result("b", 1, 1, 1, faithfulness=None)]

        s = summarise(results)

        assert s["faithfulness"] == pytest.approx(0.8)
        assert s["faithfulness_judged"] == 1


class TestRefusalDetection:

    @pytest.mark.parametrize("answer, expected", [
        ("I couldn't find relevant information in the uploaded documents.", True),
        ("I don't have enough information to answer this question from the provided documents.", True),
        ("I do not have enough information.", True),
        ("The compute-optimal budget trains a smaller model [1].", False),
    ])
    def test_known_refusal_shapes(self, answer, expected):
        from evaluation.answer_run import _is_refusal
        assert _is_refusal(answer) is expected


class TestControlQuestions:
    """A control's right answer is a refusal, so relevancy's sign is inverted for it.

    The corpus run scored x14-control-no-cross-cluster-link relevancy 0 for refusing a question
    the golden set says nothing can answer - a correct refusal counted as a failure. Controls
    are reported apart instead.
    """

    def _result(self, qid, **kw):
        from evaluation.answer_metrics import EvidenceUse
        from evaluation.answer_run import QuestionResult
        base = dict(question_id=qid, spans_documents=2, refused=False, elapsed_ms=100.0,
                    evidence=EvidenceUse(total=1, retrieved=1, cited=1),
                    citation_ok=True, out_of_range=[], weak_support=[], uncited_sentences=0)
        return QuestionResult(**{**base, **kw})

    def test_a_control_is_kept_out_of_the_relevancy_mean(self):
        from evaluation.answer_run import summarise
        results = [self._result("a", relevancy=1.0),
                   self._result("ctl", control=True, refused=True, relevancy=0.0)]

        s = summarise(results)

        assert s["relevancy"] == pytest.approx(1.0)
        assert s["relevancy_judged"] == 1

    def test_controls_are_counted_and_scored_on_refusing(self):
        from evaluation.answer_run import summarise
        results = [self._result("a", relevancy=1.0),
                   self._result("ctl1", control=True, refused=True),
                   self._result("ctl2", control=True, refused=False)]

        s = summarise(results)

        assert (s["controls"], s["controls_refused"]) == (2, 1)

    def test_a_controls_expectation_still_counts_in_the_evidence_rates(self):
        """Matching `evaluation/run.py`: an unreachable expectation stays visible as a miss."""
        from evaluation.answer_metrics import EvidenceUse
        from evaluation.answer_run import summarise
        results = [self._result("a", relevancy=1.0),
                   self._result("ctl", control=True, refused=True,
                                evidence=EvidenceUse(total=1, retrieved=0, cited=0))]

        s = summarise(results)

        assert (s["expectations"], s["cited"]) == (2, 1)
        assert s["cited_of_expected"] == pytest.approx(0.5)
