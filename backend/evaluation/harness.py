"""Scores every strategy on every golden question: the harness the retrieval work is judged by.

Takes the ports, not the application, so the same code runs against the live stack
(evaluation/run.py) and against fakes in the unit tests.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean

from core.ports import GraphSearch, Reranker, VectorIndex
from evaluation.golden_set import GoldenQuestion, GoldenSet
from evaluation.metrics import CutoffScore, macro_average, score_ranking
from evaluation.strategies import Knobs, Ranking, retrieve_all


@dataclass(frozen=True)
class QuestionScore:
    question_id: str
    scores: dict[int, CutoffScore]  # cutoff -> score
    elapsed_ms: float
    retrieved: int
    found: frozenset[int]  # expectations this strategy found within the largest cutoff


@dataclass(frozen=True)
class StrategyScore:
    strategy: str
    questions: list[QuestionScore]
    averages: dict[int, CutoffScore]  # cutoff -> macro average over the questions
    ms_per_question: float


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


Progress = Callable[[GoldenQuestion, list[Ranking]], None]


async def evaluate(golden: GoldenSet, vector_index: VectorIndex, graph_search: GraphSearch,
                   reranker: Reranker, tenant_id: str, knobs: Knobs,
                   progress: Progress | None = None) -> Evaluation:
    scored: dict[str, list[QuestionScore]] = {}
    for question in golden.questions:
        rankings = await retrieve_all(vector_index, graph_search, reranker, question, tenant_id, knobs)
        for ranking in rankings:
            matches = question.match_ranking(ranking.chunks)
            found: set[int] = set()
            for match in matches[:knobs.max_k]:
                found |= match
            scored.setdefault(ranking.strategy, []).append(QuestionScore(
                question_id=question.id,
                scores={k: score_ranking(matches, len(question.relevant), k) for k in knobs.cutoffs},
                elapsed_ms=ranking.elapsed_ms,
                retrieved=len(ranking.chunks),
                found=frozenset(found),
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
        )
        for strategy, questions in scored.items()
                      ])
