import pytest

from retrieval.fusion import reciprocal_rank_fusion


def test_items_found_by_several_retrievers_rise():
    fused = reciprocal_rank_fusion({"vector": ["a", "b", "c"], "keyword": ["c", "d"], "graph": ["c"]}, k=60)

    assert [item for item, _, _ in fused] == ["c", "a", "b", "d"]
    c = fused[0]
    assert c[1] == pytest.approx(1 / 63 + 1 / 61 + 1 / 61)
    assert c[2] == {"vector", "keyword", "graph"}


def test_ties_break_by_id_and_duplicates_count_once():
    fused = reciprocal_rank_fusion({"vector": ["b", "b", "a"], "keyword": ["a", "b"]}, k=1)
    # b: 1/2 + 1/3, a: 1/3 + 1/2 → equal, so alphabetical
    assert [item for item, _, _ in fused] == ["a", "b"]


def test_empty_lists_give_nothing():
    assert reciprocal_rank_fusion({"vector": [], "keyword": [], "graph": []}) == []


def test_a_weight_scales_one_lists_contribution():
    rankings = {"vector": ["a", "b"], "graph": ["b", "c"]}

    plain = dict((item, score) for item, score, _ in reciprocal_rank_fusion(rankings, k=60))
    weighted = dict((item, score) for item, score, _ in
                    reciprocal_rank_fusion(rankings, k=60, weights={"graph": 0.2}))

    assert plain["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert weighted["b"] == pytest.approx(1 / 62 + 0.2 / 61)
    assert weighted["a"] == plain["a"]  # an unweighted list keeps its contribution
    # the graph-only chunk falls behind the dense-only one once the graph counts for less
    assert plain["c"] > plain["a"] * 0.98 and weighted["c"] < weighted["a"]


def test_weight_zero_leaves_a_list_out_entirely():
    fused = reciprocal_rank_fusion({"vector": ["a"], "graph": ["b"]}, k=60, weights={"graph": 0.0})

    assert [(item, retrievers) for item, _, retrievers in fused] == [("a", {"vector"})]
