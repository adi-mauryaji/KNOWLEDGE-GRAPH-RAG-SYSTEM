"""The cross-encoder adapter (ADR-019), with the model injected so nothing is downloaded.

What it exists for: 10 of the 28 documents the cross-document questions need are in dense's
pool of 40 and merely ranked below 10. So the property that matters is that a candidate deep
in the fused order can reach the front, and that a bounded `top_n` can only reorder, never drop.
"""
from models.document import RetrievedChunk
from retrieval.cross_encoder_reranker import DEFAULT_MODEL, CrossEncoderReranker


class FakeCrossEncoder:
    """Scores a pair by a table keyed on the passage text; records what it was asked."""

    def __init__(self, scores: dict[str, float]):
        self.scores, self.calls = scores, []

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        self.calls.append(list(pairs))
        return [self.scores.get(passage, 0.0) for _, passage in pairs]


def chunk(chunk_id: str, text: str, fused: float) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, doc_id="d1", text=text, filename="f.pdf",
                          page_number=1, score=fused, source="hybrid")


def build(scores: dict[str, float], top_n: int | None = None):
    model = FakeCrossEncoder(scores)
    return model, CrossEncoderReranker(top_n=top_n, model=model)


def test_a_candidate_last_in_fused_order_can_reach_the_front():
    """The whole point: fusion put 'deep' last and the cross-encoder reads it as the best."""
    model, reranker = build({"shallow": 0.1, "middle": 0.2, "deep": 0.9})
    chunks = [chunk("c1", "shallow", 0.9), chunk("c2", "middle", 0.5), chunk("c3", "deep", 0.1)]

    out = reranker.rerank(chunks, "why")

    assert [c.chunk_id for c in out] == ["c3", "c2", "c1"]
    assert [c.final_score for c in out] == [0.9, 0.2, 0.1]


def test_the_query_is_paired_with_every_candidate_text():
    model, reranker = build({"a": 0.5, "b": 0.4})
    reranker.rerank([chunk("c1", "a", 0.9), chunk("c2", "b", 0.8)], "the question")
    assert model.calls == [[("the question", "a"), ("the question", "b")]]


def test_top_n_bounds_what_is_scored_and_keeps_the_rest_below_it():
    model, reranker = build({"a": 0.1, "b": 0.2}, top_n=2)
    chunks = [chunk("c1", "a", 0.9), chunk("c2", "b", 0.8), chunk("c3", "unscored", 0.7)]

    out = reranker.rerank(chunks, "why")

    # only the first two reached the model
    assert model.calls == [[("why", "a"), ("why", "b")]]
    # b outscored a, and the unread tail sits below both in fusion's own order
    assert [c.chunk_id for c in out] == ["c2", "c1", "c3"]


def test_a_bounded_rerank_drops_nothing():
    model, reranker = build({"a": 0.1}, top_n=1)
    out = reranker.rerank([chunk(f"c{i}", "a" if i == 0 else f"t{i}", 0.5) for i in range(5)], "q")
    assert len(out) == 5


def test_an_unscored_tail_keeps_its_fused_score_rather_than_a_model_number():
    """The two scales are not comparable, so the tail is not given a cross-encoder score."""
    _, reranker = build({"a": 0.9}, top_n=1)
    out = reranker.rerank([chunk("c1", "a", 0.42), chunk("c2", "tail", 0.11)], "q")
    assert out[0].final_score == 0.9
    assert out[1].final_score == 0.11


def test_no_candidates_is_not_a_model_call():
    model, reranker = build({})
    assert reranker.rerank([], "q") == []
    assert model.calls == []


def test_constructing_it_loads_nothing():
    """Building the retrieval stack must not reach the network; the model is lazy."""
    reranker = CrossEncoderReranker()
    assert reranker._model is None
    assert reranker.model_name == DEFAULT_MODEL
