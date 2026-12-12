"""Warming the cross-encoder at startup, because today the first question pays for the load.

Measured in the container on 2026-12-12, model already in the cache volume:
`CrossEncoder(...)` costs **2851 ms** and the first `predict` after it only **24 ms**, so the
whole penalty is the load. On a container with an empty cache the same stage took **21739 ms**
against a warm **1904 ms**, the difference being the 88 MB download. Either way the person who
asks the first question pays for something startup could have done while nothing was waiting.

What warming must not do is turn a model that cannot be loaded into a dead container: the
rest of the app - uploads, the document list, the graph page - does not need a reranker.
"""
import pytest

from models.document import RetrievedChunk
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.reranker import PassThroughReranker


class FakeCrossEncoder:
    """Records what it was asked to score, like the adapter's own test fake."""

    def __init__(self, scores: dict[str, float] | None = None):
        self.scores, self.calls = scores or {}, []

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        pairs = list(pairs)
        self.calls.append(pairs)
        return [self.scores.get(passage, 0.0) for _, passage in pairs]


def chunk(chunk_id: str, text: str, fused: float) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, doc_id="d1", text=text, filename="f.pdf",
                          page_number=1, score=fused, source="hybrid")


def test_warm_loads_the_model_and_scores_a_real_pair():
    """A load alone is not enough: the first `predict` is where the tokenizer and the
    graph are built, so warming has to run one."""
    model = FakeCrossEncoder()
    reranker = CrossEncoderReranker(model=model)

    reranker.warm()

    assert len(model.calls) == 1, "warming did not score anything"
    (query, passage), = model.calls[0]
    assert query and passage, "warming scored an empty pair, which skips the tokenizer"


def test_warming_does_not_change_the_ranking():
    """Guard against a warm that leaves state behind - a model in the wrong mode, a
    cached score. The order after warming must be the order without it."""
    scores = {"low": 0.1, "high": 0.9, "middle": 0.5}
    chunks = [chunk("a", "low", 0.9), chunk("b", "high", 0.5), chunk("c", "middle", 0.7)]

    cold = CrossEncoderReranker(model=FakeCrossEncoder(scores)).rerank(list(chunks), "q")
    warm_reranker = CrossEncoderReranker(model=FakeCrossEncoder(scores))
    warm_reranker.warm()
    warm = warm_reranker.rerank(list(chunks), "q")

    assert [c.chunk_id for c in warm] == [c.chunk_id for c in cold] == ["b", "c", "a"]


def test_warm_twice_does_not_reload_the_model():
    model = FakeCrossEncoder()
    reranker = CrossEncoderReranker(model=model)

    reranker.warm()
    reranker.warm()

    assert reranker.model is model


def test_a_model_that_cannot_be_loaded_does_not_fail_the_startup(monkeypatch, caplog):
    """No network, no model, and the container still has to come up: a reranker is not
    needed to upload a document or read the graph page."""
    def boom(self):
        raise OSError("We couldn't connect to huggingface.co")
    monkeypatch.setattr(CrossEncoderReranker, "model", property(boom))
    reranker = CrossEncoderReranker()

    with caplog.at_level("WARNING"):
        reranker.warm()

    assert any("huggingface.co" in r.message for r in caplog.records), \
        "a failed warm said nothing, so it would be found by a slow question instead"


def test_a_failed_warm_does_not_hide_the_broken_model_from_a_question(monkeypatch):
    """Swallowing the warm must not swallow the failure: a question that needs the model
    still fails, rather than silently returning the fused order as if it had reranked."""
    def boom(self):
        raise OSError("no model")
    monkeypatch.setattr(CrossEncoderReranker, "model", property(boom))
    reranker = CrossEncoderReranker()
    reranker.warm()

    with pytest.raises(OSError):
        reranker.rerank([chunk("a", "text", 0.5)], "q")


def test_the_passthrough_reranker_can_be_warmed_and_does_nothing():
    """It is on the same port, so startup calls `warm` without asking which adapter it got."""
    reranker = PassThroughReranker()

    reranker.warm()

    chunks = [chunk("a", "x", 0.2), chunk("b", "y", 0.9)]
    assert [c.chunk_id for c in reranker.rerank(chunks, "q")] == ["b", "a"]
