"""The pair arithmetic behind ADR-033, which is where I got it wrong first.

`only_at_two_hops` was committed (9a61058) with no unit test, so these cover it too: the
difference of the two reach maps, and - the part that matters - how many of those pairs are
bridged by a document the citation expansion could seed on, which is what makes a two-hop-only
PAIR fail to be a two-hop-only QUESTION.

A fake store stands in for Neo4j so the reach maps are stated rather than queried; the live
figures (53 of 53 bridged, median 4) are in the vault, not here.
"""
from __future__ import annotations

from evaluation.citation_pairs import bridge_summary, bridges, only_at_two_hops


class FakeStore:
    """related_documents as the port returns it: (doc_id, score, hows) rows."""

    def __init__(self, reach: dict[int, dict[str, set[str]]]):
        self.reach = reach

    def related_documents(self, seeds, tenant_id, limit, max_hops):
        out: set[str] = set()
        for seed in seeds:
            out |= self.reach[max_hops].get(seed, set())
        return [(d, 1.0, ["cited_by@1"]) for d in sorted(out)][:limit]


def test_only_at_two_hops_is_the_difference_of_the_two_reach_maps():
    store = FakeStore({1: {"a": {"c"}, "b": {"c"}, "c": {"a", "b"}},
                       2: {"a": {"b", "c"}, "b": {"a", "c"}, "c": {"a", "b"}}})

    pairs = only_at_two_hops(store, ["a", "b", "c"], "t")  # type: ignore[arg-type]

    assert pairs == {frozenset({"a", "b"})}, "a-c and b-c are already one hop"


def test_a_pair_reachable_at_one_hop_is_not_listed_however_many_paths_two_hops_finds():
    """The tool's whole point is the pairs the SECOND hop adds, not the ones it confirms."""
    store = FakeStore({1: {"a": {"b"}, "b": {"a"}}, 2: {"a": {"b"}, "b": {"a"}}})

    assert only_at_two_hops(store, ["a", "b"], "t") == set()  # type: ignore[arg-type]

def test_a_bridge_is_a_document_one_hop_from_both_ends():
    """What makes a two-hop-only pair useless as a question on its own (ADR-033): the
    expansion seeds on documents, so a seed that is a bridge reaches the far end in one hop."""
    one_hop = {"a": {"c"}, "b": {"c"}, "c": {"a", "b"}, "d": {"a"}}

    assert bridges(frozenset({"a", "b"}), one_hop) == {"c"}, "d reaches only a"


def test_the_ends_themselves_are_never_called_bridges():
    """A document one hop from itself would otherwise count, and `a <-> a` is not a pair."""
    one_hop = {"a": {"a", "b"}, "b": {"a", "b"}}

    assert bridges(frozenset({"a", "b"}), one_hop) == set()


def test_the_summary_counts_the_pairs_that_have_one_and_warns_about_what_that_means():
    """The bare pair count is what misled me: 53 pairs reads like 53 questions."""
    one_hop = {"a": {"c"}, "b": {"c"}, "c": {"a", "b"}, "x": set(), "y": set()}

    out = bridge_summary({frozenset({"a", "b"}), frozenset({"x", "y"})}, one_hop)

    assert "bridged by an ingested document: 1 of 2" in out
    assert "does NOT test the second hop" in out


def test_the_summary_says_so_rather_than_dividing_by_zero_on_an_empty_graph():
    assert bridge_summary(set(), {}) == "no pairs, so no bridges"
