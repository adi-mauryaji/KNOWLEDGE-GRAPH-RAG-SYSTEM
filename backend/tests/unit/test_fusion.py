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
