"""The instrument that measures what the token ceiling costs the prompt, without an LLM.

Its one claim is that the BUDGET is the only variable: retrieval runs once per question and
every arm truncates that same ranked list. ADR-027 learned why that matters - arms that
re-retrieve also change `pool_size`, so the reranker reads a different list and the comparison
stops being about the budget at all.
"""
import pytest

from evaluation.context_run import UNCAPPED, measure
from evaluation.golden_set import GoldenSet
from fakes import FakeGraphSearch, FakeVectorIndex, chunk
from retrieval.context_builder import ContextBuilder
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import PassThroughReranker

PHRASE = "fully integrated in both directions"


def golden() -> GoldenSet:
    return GoldenSet.model_validate({
        "name": "two questions",
        "tenant_id": "t1",
        "questions": [
            {"id": "q1", "question": "what is it?",
             "relevant": [{"filename": "f.pdf", "must_contain": [PHRASE]}]},
            {"id": "q2", "question": "and again?",
             "relevant": [{"filename": "f.pdf", "must_contain": ["never written anywhere"]}]},
        ],
    })


def retriever(budget: int = 4000) -> HybridRetriever:
    """Three chunks of 120 characters each: 30 estimated tokens apiece."""
    filler = "word " * 24
    hits = [chunk("c1", 0.9, text=f"{filler} {PHRASE}"),
            chunk("c2", 0.8, text=filler),
            chunk("c3", 0.7, text=filler)]
    return HybridRetriever(FakeVectorIndex(hits=hits), FakeGraphSearch(), PassThroughReranker(),
                           context_builder=ContextBuilder(budget), min_score=0.4)


async def test_the_budget_is_the_only_variable_and_retrieval_runs_once_per_question():
    r = retriever()
    vector = r.vector_index
    assert isinstance(vector, FakeVectorIndex)

    result = await measure(r, golden(), top_k=3, budgets=[30, 1000], tenant_id="t1")

    assert len(vector.search_calls) == 2, "one retrieval a question, not one an arm"
    # 30 tokens holds one chunk, 1000 holds all three
    assert [q["arms"]["30"]["chunks_in_prompt"] for q in result["questions"]] == [1, 1]
    assert [q["arms"]["1000"]["chunks_in_prompt"] for q in result["questions"]] == [3, 3]


async def test_an_expectation_the_ceiling_cuts_is_reported_as_lost_to_the_ceiling():
    """The number the whole script exists for: a passage retrieved, ranked, and never shown."""
    filler = "word " * 24
    hits = [chunk("c1", 0.9, text=filler),
            chunk("c2", 0.8, text=f"{filler} {PHRASE}")]
    r = HybridRetriever(FakeVectorIndex(hits=hits), FakeGraphSearch(), PassThroughReranker(),
                        context_builder=ContextBuilder(4000), min_score=0.4)

    result = await measure(r, golden(), top_k=2, budgets=[30, 1000], tenant_id="t1")
    q1 = result["questions"][0]

    assert q1["expectations_in_ranked"] == 1
    assert q1["arms"]["30"]["expectations_in_prompt"] == 0
    assert q1["arms"]["30"]["lost_to_the_ceiling"] == [f'f.pdf · "{PHRASE}"']
    assert q1["arms"]["1000"]["expectations_in_prompt"] == 1
    assert q1["arms"]["1000"]["lost_to_the_ceiling"] == []
    assert result["totals"]["arms"]["30"]["expectations_in_prompt"] == 0
    assert result["totals"]["arms"]["1000"]["expectations_in_prompt"] == 1


async def test_the_retriever_is_handed_back_with_its_own_ceiling():
    """A lifted ceiling left behind would silently widen the next caller's context."""
    r = retriever(budget=4000)
    await measure(r, golden(), top_k=3, budgets=[1000], tenant_id="t1")
    assert r.context_builder.max_tokens == 4000


async def test_the_ceiling_is_restored_even_when_a_question_raises():
    """The failure has to be a TOTAL outage since graceful degradation shipped: one dead
    retriever is now survived rather than raised, so only every retriever failing still
    propagates. What this test is for - the `finally` restores the ceiling - is unchanged."""
    class Exploding(FakeVectorIndex):
        def search(self, query, top_k, doc_ids, tenant_id, min_score=0.5):
            raise RuntimeError("qdrant down")

        def keyword_search(self, query, top_k, doc_ids, tenant_id):
            raise RuntimeError("qdrant down")

    class ExplodingGraph(FakeGraphSearch):
        def search(self, query, top_k, doc_ids, tenant_id):
            raise RuntimeError("neo4j down")

    r = HybridRetriever(Exploding(), ExplodingGraph(), PassThroughReranker(),
                        context_builder=ContextBuilder(4000))
    with pytest.raises(RuntimeError):
        await measure(r, golden(), top_k=3, budgets=[1000], tenant_id="t1")
    assert r.context_builder.max_tokens == 4000
    assert UNCAPPED > 4000
