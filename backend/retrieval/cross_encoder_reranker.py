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
`ms-marco-MiniLM-L-6-v2` costs **~60 ms a real chunk**, so ~1.3 s for the configured `top_n`
of 20 against ~5 ms for fusion alone. That is a product constraint to carry into Phase 3
(batching, or warming the model at startup), not a reason to skip the quality question. A
synthetic probe on short passages read 24 ms a pair, which under-predicted it by 2.5x - real
chunks tokenize longer, and that is why the figure above is the measured one.

No new dependency: `sentence-transformers` is already installed for the BGE embedder, and
`CrossEncoder` ships with it. The model is downloaded once to the Hugging Face cache; nothing
is fetched at import, so a test that does not ask for a model never touches the network.
"""
from __future__ import annotations

import math

from models.document import RetrievedChunk
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# What `warm` scores. Long enough to tokenize like a real pair rather than a word.
WARM_PAIR = ("what is a digital twin",
             "A digital twin is a virtual representation of a physical asset that is "
             "updated with its data, so the model and the thing stay in step.")


class CrossEncoderReranker:
    """Re-scores (query, passage) pairs with a cross-encoder and re-sorts by that score.

    `top_n` bounds how many candidates are scored, because cost is linear in them. None scores
    every candidate, which is what the measurement needs: a passage sitting at rank 40 cannot
    be lifted by a reranker that only looks at the first 20.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, top_n: int | None = None,
                 batch_size: int = 16, max_length: int = 512, sigmoid: bool = True, model=None):
        self.model_name = model_name
        self.top_n = top_n
        self.batch_size = batch_size
        self.max_length = max_length
        self.sigmoid = sigmoid
        self._model = model          # injected in tests; otherwise loaded on first use

    @property
    def model(self):
        """Loaded on first use, not at import: building the stack must not download a model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading cross-encoder {self.model_name}")
            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        return self._model

    def warm(self) -> None:
        """Load the model and score one pair now, so the first question does not.

        Measured in the container with the model already cached: `CrossEncoder(...)` costs
        2851 ms and the first `predict` 24 ms, so a load alone is not the whole story - the
        pair is what builds the tokenizer and the graph. With an empty cache the first rerank
        stage took 21739 ms against a warm 1904 ms, the 88 MB download being the difference;
        warming moves that behind the health check's start period, where nothing is waiting.

        A failure is logged and swallowed. Nothing else in the app needs a reranker, so a
        model that cannot be loaded must not keep uploads, the document list and the graph
        page down - and a question that does need it still raises on its own (ADR-036).
        """
        try:
            self.model.predict([WARM_PAIR], batch_size=self.batch_size,
                               show_progress_bar=False)
        except Exception as error:
            logger.warning("cross-encoder warm-up failed; the first question will pay for the "
                           f"load, or fail: {error}")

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
            chunk.final_score = self._squash(float(score))
        ranked = sorted(scored, key=lambda c: c.final_score, reverse=True)

        # The tail was never read by the model, so it cannot be compared with the scored ones.
        # It keeps fusion's order and sits below them, and its final_score stays the fused
        # score it arrived with rather than a number from a different scale.
        for chunk in tail:
            chunk.final_score = chunk.score
        return ranked + tail

    def _squash(self, score: float) -> float:
        """A cross-encoder emits an unbounded logit, and `final_score` is shown to the reader
        as "Relevance" by the citation display. Unsquashed, a perfectly good passage reads as
        `Relevance: -1.28`, which looks like a bug. Sigmoid is **monotonic**, so every ranking,
        every metric and every test result is bit-for-bit unchanged by it; all it does is make
        the number legible, in the way this model family's single logit is conventionally read.
        """
        if not self.sigmoid:
            return score
        return 1.0 / (1.0 + math.exp(-score)) if -60 < score < 60 else float(score > 0)
