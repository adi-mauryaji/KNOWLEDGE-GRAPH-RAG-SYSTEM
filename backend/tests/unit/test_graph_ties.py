"""The tie accounting and the scoring sweep, on hand-made rankings (no Neo4j, no LLM).

These are the parts that decide a verdict, so they are pinned here rather than trusted:
the ADR-046 figures are only as good as the grouping, the reordering and the bound.
"""
import pytest

from evaluation.golden_set import Expectation, GoldenQuestion
from evaluation.graph_scoring import BREAKS, aggregate
from evaluation.graph_ties import (T_TIED_SHARE, measure_question, reorder, summarise,
                                   tie_groups, verdict)


def q(n_expectations: int = 2) -> GoldenQuestion:
    return GoldenQuestion(
        id="q-test", question="who named the digital twin",
        relevant=[Expectation(filename=f"f{i}.pdf", must_contain=["x"])
                  for i in range(n_expectations)])


# --- grouping -------------------------------------------------------------------------

def test_equal_scores_group_and_order_is_kept():
    assert tie_groups([3.0, 3.0, 2.0, 1.0, 1.0, 1.0]) == [[0, 1], [2], [3, 4, 5]]


def test_a_float_whisker_is_the_same_score():
    """Scores are sums of floats, so two chunks reached by one entity can differ in the last
    bit. That is one tie group for every purpose that matters."""
    assert tie_groups([1.0, 1.0 + 1e-15, 1.0 + 1e-3]) == [[0, 1], [2]]


def test_a_strictly_descending_list_has_no_group():
    groups = tie_groups([5.0, 4.0, 3.0])
    assert groups == [[0], [1], [2]] and all(len(g) == 1 for g in groups)


# --- reordering, which is what the bound measures -------------------------------------

def test_reorder_moves_relevance_inside_a_group_and_never_across_one():
    matches = [frozenset(), frozenset({0}), frozenset(), frozenset({1})]
    groups = [[0, 1], [2, 3]]
    assert reorder(matches, groups, relevant_first=True) == [
        frozenset({0}), frozenset(), frozenset({1}), frozenset()]
    assert reorder(matches, groups, relevant_first=False) == [
        frozenset(), frozenset({0}), frozenset(), frozenset({1})]


def test_a_tie_group_that_straddles_the_cutoff_is_what_luck_decides():
    """One relevant chunk inside a 3-wide tie group around rank 2: best luck puts it in the
    top 2, worst luck puts it third, and recall@2 differs. That spread IS the cost."""
    scores = [9.0, 5.0, 5.0, 5.0]
    matches = [frozenset(), frozenset(), frozenset(), frozenset({0})]
    row = measure_question(q(1), [f"c{i}" for i in range(4)], scores, matches, k=2)
    assert row.tied == 3 and row.largest_group == 3
    assert (row.recall_worst, row.recall_best) == (0.0, 1.0)
    assert row.decided_by_luck


def test_no_tie_means_no_luck_and_one_figure():
    row = measure_question(q(1), ["a", "b"], [2.0, 1.0],
                           [frozenset(), frozenset({0})], k=2)
    assert row.tied == 0
    assert row.recall_worst == row.recall_shipped == row.recall_best == 1.0
    assert not row.decided_by_luck


def test_recall_at_the_full_list_length_cannot_be_decided_by_luck():
    """Why the probe asks the graph for the POOL and scores at 10: recall@k over a list of
    exactly k is the same whatever the order, so a bound can only be read on a deeper pool."""
    matches = [frozenset(), frozenset({0})]
    row = measure_question(q(1), ["a", "b"], [1.0, 1.0], matches, k=2)
    assert row.tied == 2 and not row.decided_by_luck


# --- the gate -------------------------------------------------------------------------

def test_the_gate_is_arithmetic():
    summary = summarise([measure_question(q(1), ["a", "b"], [1.0, 1.0],
                                          [frozenset({0}), frozenset()], k=2)], k=2)
    passing = verdict({**summary, "tied_share": 0.2, "recall2_shipped": 0.9, "recall2_worst": 0.8},
                      {"tied_share": 0.9, "shipped": 0.5}, k=2)
    assert [ok for _, ok, _ in passing] == [True, True, True]

    failing = verdict({**summary, "tied_share": 0.9, "recall2_shipped": 0.4, "recall2_worst": 0.1},
                      {"tied_share": 0.9, "shipped": 0.5}, k=2)
    assert [ok for _, ok, _ in failing] == [False, False, False]


def test_the_tied_share_threshold_is_the_one_the_module_documents():
    assert T_TIED_SHARE == 0.40


# --- the sweep's aggregation ----------------------------------------------------------

def rows(*triples):
    """(entity id, chunk, score, df, the chunk's own mention count)"""
    return [{"eid": e, "chunk_id": c, "score": s, "df": df, "chunk_mentions": m}
            for e, c, s, df, m in triples]


def test_aggregate_sums_per_chunk_and_counts_distinct_entities():
    agg, cover, mentions = aggregate(
        rows(("e1", "c1", 2.0, 1, 7), ("e2", "c1", 3.0, 1, 7), ("e1", "c2", 2.0, 1, 2)),
        weight=lambda r, n: r["score"], corpus=100)
    assert agg == {"c1": 5.0, "c2": 2.0}
    assert cover == {"c1": 2, "c2": 1}
    assert mentions == {"c1": 7, "c2": 2}


def test_idf_makes_a_singleton_entity_outweigh_a_hub_one():
    import math
    weight = lambda r, n: r["score"] * math.log(1 + n / r["df"])
    agg, _, _ = aggregate(rows(("hub", "c-hub", 5.0, 111, 9), ("rare", "c-rare", 5.0, 1, 9)),
                          weight=weight, corpus=3860)
    assert agg["c-rare"] > agg["c-hub"]
    # and by the ratio the formula states, not merely in the right direction
    assert agg["c-rare"] / agg["c-hub"] == pytest.approx(
        math.log(1 + 3860 / 1) / math.log(1 + 3860 / 111), rel=1e-9)


@pytest.mark.parametrize("break_name,expected", [
    # c-late was created last, so the uuid7 tie-break puts it last
    ("id", ["c-early", "c-late"]),
    # c-late mentions fewer entities in total, so specificity reads it as more about the match
    ("specificity", ["c-late", "c-early"]),
])
def test_a_tie_break_decides_what_the_score_cannot(break_name, expected):
    agg = {"c-early": 1.0, "c-late": 1.0}
    cover, mentions = {"c-early": 1, "c-late": 1}, {"c-early": 30, "c-late": 3}
    assert sorted(agg, key=BREAKS[break_name](agg, cover, mentions)) == expected


def test_coverage_breaks_a_tie_towards_the_chunk_naming_more_of_the_question():
    agg = {"one": 2.0, "two": 2.0}
    assert sorted(agg, key=BREAKS["coverage"](agg, {"one": 1, "two": 2}, {"one": 5, "two": 5})) == [
        "two", "one"]


def test_a_tie_break_never_outranks_the_score_itself():
    agg = {"weak": 1.0, "strong": 9.0}
    cover, mentions = {"weak": 9, "strong": 1}, {"weak": 1, "strong": 99}
    for name in BREAKS:
        assert sorted(agg, key=BREAKS[name](agg, cover, mentions))[0] == "strong", name
