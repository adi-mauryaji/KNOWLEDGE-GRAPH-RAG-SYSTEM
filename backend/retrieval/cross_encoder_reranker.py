"""A cross-encoder behind the `Reranker` port (ADR-019), the slot ADR-003 left for one.

Why this and not another retriever: of the 28 documents the 13 cross-document questions need,
16 are already in dense's top 10, **10 are in its pool of 40 and merely ranked below 10**, and
only 2 are absent from the pool entirely (ADR-018). The passages are being found and not
surfaced, and reordering is the only thing that addresses that. The four ₹0 knobs were measured
first and none of them moved it: RRF k gains nothing over 60 once the citation list is on,
`MIN_RELEVANCE_SCORE` cuts nothing at any value, and the graph weight changes nothing because
the entity graph holds chunks for 3 of 44 documents.

Dense and BM25 score a query and a passage separately and compare the two vectors; a
cross-encoder reads the pair together, which is why it ranks better and why it cannot be used
for search - it has to run on every candidate. Measured here on a Ryzen 5 5500U with no GPU,
`ms-marco-MiniLM-L-6-v2` scores **40 pairs in ~974 ms, about 24 ms a pair**, against ~38 ms
for the whole dense search. So it is ~20x the query cost of everything before it, and that is
a product constraint to carry into Phase 3 (a smaller `top_n`, batching), not a reason to skip
the quality question.

No new dependency: `sentence-transformers` is already installed for the BGE embedder, and
`CrossEncoder` ships with it. The model is downloaded once to the Hugging Face cache; nothing
is fetched at import, so a test that does not ask for a model never touches the network.
"""
from __future__ import annotations

from models.document import RetrievedChunk
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """Re-scores (query, passage) pairs with a cross-encoder and re-sorts by that score.

    `top_n` bounds how many candidates are scored, because cost is linear in them. None scores
    every candidate, which is what the measurement needs: a passage sitting at rank 40 cannot
    be lifted by a reranker that only looks at the first 20.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, top_n: int | None = None,
                 batch_size: int = 16, max_length: int = 512, model=None):
        self.model_name = model_name
        self.top_n = top_n
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = model          # injected in tests; otherwise loaded on first use

    @property
    def model(self):
        """Loaded on first use, not at import: building the stack must not download a model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading cross-encoder {self.model_name}")
            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        return self._model

    def rerank(self, chunks: list[RetrievedChunk], query: str) -> list[RetrievedChunk]:
        """The scored candidates first, in cross-encoder order; any unscored tail keeps its
        fused order below them, so bounding `top_n` can only reorder, never drop."""
        if not chunks:
            return []
        scored, tail = (chunks, []) if self.top_n is None else (chunks[:self.top_n],
                                                               chunks[self.top_n:])
        scores = self.model.predict([(query, chunk.text) for chunk in scored],
                                    batch_size=self.batch_size, show_progress_bar=False)
        for chunk, score in zip(scored, scores):
            chunk.final_score = float(score)
        ranked = sorted(scored, key=lambda c: c.final_score, reverse=True)

        # The tail was never read by the model, so it cannot be compared with the scored ones.
        # It keeps fusion's order and sits below them, and its final_score stays the fused
        # score it arrived with rather than a number from a different scale.
        for chunk in tail:
            chunk.final_score = chunk.score
        return ranked + tail
