"""Scores every strategy on every golden question: the harness the retrieval work is judged by.

Takes the ports, not the application, so the same code runs against the live stack
(evaluation/run.py) and against fakes in the unit tests.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from statistics import fmean

from core.ports import CitationExpansion, GraphSearch, Reranker, VectorIndex
from evaluation.golden_set import GoldenQuestion, GoldenSet, normalise
from evaluation.metrics import CutoffScore, connection_score, macro_average, score_ranking
from evaluation.strategies import GRAPH, KEYWORD, VECTOR, Knobs, Ranking, retrieve_all

# The lists a citation hop is judged against: a chunk one of them holds at any rank was
# already in reach, so surfacing it is a ranking win and not a reach (ADR-021).
PRIMITIVE_LISTS = frozenset({VECTOR, KEYWORD, GRAPH})


@dataclass(frozen=True)
class QuestionScore:
    question_id: str
    scores: dict[int, CutoffScore]  # cutoff -> score
    elapsed_ms: float
    retrieved: int
    found: frozenset[int]  # expectations this strategy found within the largest cutoff
    # The documents present in the top max_k at all, matched passage or not. connection@k is
    # strict on purpose - it wants a RELEVANT passage from every document - so a 0.0 alone
    # cannot say whether the document was never retrieved or was retrieved and the expected
    # passage missed. Those call for different work (a citation-aware hop against better
    # ranking), so the two are reported apart.
    documents_reached: frozenset[str] = frozenset()
    # cutoff -> 1.0 if the top k reached every document the answer spans, 0.0 if not,
    # None when the question spans fewer than two documents (metric does not apply)
    connection: dict[int, float | None] = field(default_factory=dict)
    # Expectations satisfied within max_k by a chunk that is absent from the dense, BM25 and
    # graph lists ENTIRELY - not merely ranked below k in them. This is the citation hop's own
    # job and it is not what recall@k measures: a hop can lift a question's score by agreeing
    # with dense about a chunk dense already had, which is a boost rather than a reach, and
    # the two call for different work. Defined against the primitive lists rather than against
    # a chunk's `source`, because `source` on the citation list's own row says only that the
    # hop returned the chunk, not that nothing else did (ADR-021).
    found_beyond_the_pool: frozenset[int] = frozenset()


@dataclass(frozen=True)
class StrategyScore:
    strategy: str
    questions: list[QuestionScore]
    averages: dict[int, CutoffScore]  # cutoff -> macro average over the questions
    ms_per_question: float
    # cutoff -> share of cross-document questions whose every document was reached;
    # None when the golden set holds no cross-document question
    connection_averages: dict[int, float | None] = field(default_factory=dict)
    connection_questions: int = 0
    # questions where an expected passage in the top max_k is one no primitive list held
    beyond_pool_questions: int = 0


@dataclass(frozen=True)
class Evaluation:
    golden: GoldenSet
    tenant_id: str
    knobs: Knobs
    strategies: list[StrategyScore]
    reranker: str = "unknown"  # the configured Reranker's class, named in the report

    def unreachable(self) -> dict[str, list[int]]:
        """Expectations no strategy found at all: a stale golden set, or a document never ingested."""
        missing: dict[str, list[int]] = {}
        for question in self.golden.questions:
            found: set[int] = set()
            for strategy in self.strategies:
                for scored in strategy.questions:
                    if scored.question_id == question.id:
                        found |= scored.found
            absent = [i for i in range(len(question.relevant)) if i not in found]
            if absent:
                missing[question.id] = absent
        return missing


def _connection_average(questions: list[QuestionScore], k: int) -> float | None:
    """Averaged over the cross-document questions only; None when there are none."""
    values = [value for q in questions if (value := q.connection.get(k)) is not None]
    return fmean(values) if values else None


Progress = Callable[[GoldenQuestion, list[Ranking]], None]


async def evaluate(golden: GoldenSet, vector_index: VectorIndex, graph_search: GraphSearch,
                   reranker: Reranker, tenant_id: str, knobs: Knobs,
                   progress: Progress | None = None,
                   citations: CitationExpansion | None = None) -> Evaluation:
    scored: dict[str, list[QuestionScore]] = {}
    for question in golden.questions:
        rankings = await retrieve_all(vector_index, graph_search, reranker, question, tenant_id,
                                      knobs, citations)
        # every chunk id the dense, BM25 and graph lists held for this question, at any rank:
        # the pool a citation hop has to reach BEYOND to have reached anything
        pool_ids = {chunk.chunk_id
                    for ranking in rankings if ranking.strategy in PRIMITIVE_LISTS
                    for chunk in ranking.chunks}
        for ranking in rankings:
            matches = question.match_ranking(ranking.chunks)
            found: set[int] = set()
            for match in matches[:knobs.max_k]:
                found |= match
            scored.setdefault(ranking.strategy, []).append(QuestionScore(
                question_id=question.id,
                scores={k: score_ranking(matches, len(question.relevant), k) for k in knobs.cutoffs},
                connection={k: connection_score(matches, question.expectation_documents, k)
                            for k in knobs.cutoffs},
                elapsed_ms=ranking.elapsed_ms,
                retrieved=len(ranking.chunks),
                found=frozenset(found),
                documents_reached=frozenset(
                    normalise(c.filename) for c in ranking.chunks[:knobs.max_k] if c.filename),
                found_beyond_the_pool=frozenset(
                    index
                    for chunk, match in zip(ranking.chunks[:knobs.max_k], matches[:knobs.max_k])
                    if chunk.chunk_id not in pool_ids
                    for index in match),
            ))
        if progress:
            progress(question, rankings)

    return Evaluation(golden=golden, tenant_id=tenant_id, knobs=knobs, reranker=type(reranker).__name__,
                      strategies=[
        StrategyScore(
            strategy=strategy,
            questions=questions,
            averages={k: macro_average([q.scores[k] for q in questions]) for k in knobs.cutoffs},
            ms_per_question=fmean(q.elapsed_ms for q in questions),
            connection_averages={k: _connection_average(questions, k) for k in knobs.cutoffs},
            connection_questions=sum(
                1 for q in questions if q.connection.get(knobs.max_k) is not None),
            beyond_pool_questions=sum(1 for q in questions if q.found_beyond_the_pool),
        )
        for strategy, questions in scored.items()
                      ])
