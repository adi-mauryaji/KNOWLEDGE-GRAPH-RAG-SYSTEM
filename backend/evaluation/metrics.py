"""Retrieval metrics in plain Python (no new library; the Capability Registry is full, ADR-024).

Relevance is binary and passage-level: a golden question names the passages that answer it, and a
retrieved chunk is relevant when it matches one of them. Nothing here knows about retrievers, so
the same scoring applies to a dense, BM25, graph or fused ranking.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean


@dataclass(frozen=True)
class CutoffScore:
    """One ranking at one cutoff k; also the shape of a macro average over questions."""
    k: int
    recall: float     # expected passages found in the top k / expected passages
    precision: float  # relevant chunks in the top k / k
    mrr: float        # 1 / rank of the first relevant chunk in the top k, 0 when there is none
    hit: float        # 1.0 when the top k holds any relevant chunk (averaged: hit rate)


def score_ranking(matches: Sequence[frozenset[int]], expected: int, k: int) -> CutoffScore:
    """matches[i] = the expectations satisfied by the chunk at rank i+1, best first.

    `expected` is how many passages the question expects; recall counts distinct expectations,
    so two retrieved chunks matching the same passage do not count twice.
    """
    if k < 1:
        raise ValueError(f"cutoff k must be at least 1, got {k}")
    top = matches[:k]
    found: set[int] = set().union(*top) if top else set()
    relevant_ranks = [rank for rank, m in enumerate(top, start=1) if m]
    return CutoffScore(
        k=k,
        recall=len(found) / expected if expected else 0.0,
        precision=len(relevant_ranks) / k,
        mrr=1.0 / relevant_ranks[0] if relevant_ranks else 0.0,
        hit=1.0 if relevant_ranks else 0.0,
    )


def macro_average(scores: Sequence[CutoffScore]) -> CutoffScore:
    """Every question weighs the same, however many passages it expects."""
    if not scores:
        raise ValueError("no scores to average")
    ks = {s.k for s in scores}
    if len(ks) != 1:
        raise ValueError(f"cannot average scores at different cutoffs: {sorted(ks)}")
    return CutoffScore(
        k=scores[0].k,
        recall=fmean(s.recall for s in scores),
        precision=fmean(s.precision for s in scores),
        mrr=fmean(s.mrr for s in scores),
        hit=fmean(s.hit for s in scores),
    )
