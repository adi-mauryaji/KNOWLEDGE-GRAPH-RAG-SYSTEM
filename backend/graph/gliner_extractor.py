"""The Extractor port, run locally on the CPU with GLiNER instead of an LLM (ADR-042).

Why this adapter exists: on the Gemini free tier (500 extraction calls a day, ADR-028) the
44-document corpus needs ~4000 calls, so entity extraction is a **6-day** job that no
measuring day can contain — and so the corpus has been sitting with an empty entity graph
and a `graph` row of 0.000. GLiNER is a zero-shot span-labelling model: one forward pass per
chunk, no API, no quota, no money, and the same answer every time for the same text.

What it does NOT do: relationships. GLiNER labels spans; it has no relation head, so this
adapter returns `relationships=[]` and the graph gets `(:Chunk)-[:MENTIONS]->(:Entity)`
edges only. That is deliberate and it is the bulk of what graph retrieval reads
(`Neo4jGraphStore.search` scores a chunk by the entities it mentions, and a neighbour of a
matched entity at half weight), so entity-entity edges are a second question, measured on
its own and answered from the MENTIONS already in the graph rather than by a second model.

The model's own limits, read from `gliner_config.json` and not guessed: `max_len` 384 tokens
of input and `max_width` 12 words per span, which is why long text is windowed here rather
than silently truncated by the model.
"""
from __future__ import annotations

import re
import time
from typing import Protocol, cast

from models.graph import Entity, ExtractionResult
from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)

# GLiNER is zero-shot: these ARE the prompt. The keys are what the model is asked for and
# the values are this project's closed type vocabulary (models/graph.py), so nothing
# downstream has to learn a second set of names. Measured against the alternative phrasing
# ("software or model or algorithm", "method or concept or theory") in ADR-042.
DEFAULT_LABELS: dict[str, str] = {
    "person": "Person",
    "organization": "Organization",
    "technology": "Technology",
    "concept": "Concept",
    "location": "Location",
}

# A span GLiNER returns is kept only if it still looks like a name after this.
_EDGE_JUNK = re.compile(r"^[^\w]+|[^\w]+$")
_HAS_LETTER = re.compile(r"[^\W\d_]")
MIN_NAME_LEN = 2
MAX_NAME_LEN = 100   # the LLM adapter's bound, so both extractors write the same shapes
MAX_NAME_WORDS = 8


def clean_name(raw: str) -> str | None:
    """A span as an entity name, or None when it is not one.

    GLiNER hands back the text it marked, which can carry a trailing bracket, a line break
    from the PDF, or a whole clause. `Entity` would accept most of that; the graph would then
    hold keys no question can ever match.
    """
    name = _EDGE_JUNK.sub("", " ".join((raw or "").split()))
    if not (MIN_NAME_LEN <= len(name) <= MAX_NAME_LEN):
        return None
    if len(name.split()) > MAX_NAME_WORDS:
        return None
    if not _HAS_LETTER.search(name):
        return None
    return name


# GLiNER's own word splitter (`WhitespaceTokenSplitter`): a word, or a single character of
# punctuation. Counting with it and not with `str.split()` is the whole point - measured on
# this corpus, 280 whitespace words of a court opinion are 406 of these, and the model
# truncated the tail at its `max_len` of 384 without raising anything the pipeline could see.
_GLINER_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")


def windows(text: str, max_words: int, overlap: int) -> list[str]:
    """Text in windows the model can take whole, overlapping so a span is not cut in two.

    Cut points are character offsets of the model's own words, so a window is a verbatim
    slice of the chunk: splitting on the regex and re-joining would turn "U.S." into "U . S ."
    and hand the graph a name no question can match.
    """
    spans = [m.span() for m in _GLINER_WORD.finditer(text)]
    if not spans:
        return []
    if len(spans) <= max_words:
        return [text]
    step = max(1, max_words - overlap)
    out = []
    for i in range(0, len(spans), step):
        window = spans[i:i + max_words]
        if not window:
            break
        out.append(text[window[0][0]:window[-1][1]])
    return out


class SpanModel(Protocol):
    """The two GLiNER methods this adapter uses, so a test can stand in for 843 MB."""

    def predict_entities(self, text: str, labels: list[str],
                         threshold: float = ...) -> list[dict]: ...

    def batch_predict_entities(self, texts: list[str], labels: list[str],
                               threshold: float = ...) -> list[list[dict]]: ...


class GLiNERExtractor:
    """Extractor port, local CPU. One model per process; `warm()` pays the load up front."""

    def __init__(self, model_name: str | None = None, threshold: float | None = None,
                 max_words: int | None = None, overlap: int | None = None,
                 max_entities: int | None = None, threads: int | None = None,
                 labels: dict[str, str] | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.GLINER_MODEL
        self.threshold = settings.GLINER_THRESHOLD if threshold is None else threshold
        self.max_words = settings.GLINER_MAX_WORDS if max_words is None else max_words
        self.overlap = settings.GLINER_WINDOW_OVERLAP if overlap is None else overlap
        self.max_entities = (settings.GLINER_MAX_ENTITIES_PER_CHUNK
                             if max_entities is None else max_entities)
        self.threads = settings.GLINER_THREADS if threads is None else threads
        self.labels = dict(labels or DEFAULT_LABELS)
        self._model: SpanModel | None = None

    # ── the model ────────────────────────────────────────────────────────────────────────
    def warm(self) -> None:
        """Load the weights now, so the first chunk of the first upload is not charged for it.

        This used to say the worker called it. Nothing did: `main.py` warmed only the
        reranker and `worker.py` warmed nothing, so for the whole life of this adapter the
        first upload after a restart paid the load inline - ~350 MB off disk, measured at
        **3.0-4.7 s** warm and far worse under memory pressure, where the same load once took
        992 s on a host with 459 MB free (ADR-051). Whoever starts ingestion calls this now;
        the load being on the Extractor port is what lets them do it without a `getattr`.

        A failure is NOT swallowed, unlike the reranker's: a question can still be answered
        without a reranker, but an extractor that cannot load has no fallback and every
        chunk it is handed would fail one at a time, which reads downstream as an empty
        graph - the state ADR-042 exists to end.
        """
        self._load()

    def _load(self) -> SpanModel:
        model = self._model
        if model is None:
            import torch                      # imported here: the API process needs neither
            from gliner import GLiNER         # torch nor 843 MB of weights to serve a query
            if self.threads > 0:
                torch.set_num_threads(self.threads)
            started = time.perf_counter()
            loaded = GLiNER.from_pretrained(self.model_name)
            loaded.eval()
            # GLiNER's own classes take more arguments than this adapter passes; the cast
            # says "these two methods are all we use", which is what SpanModel declares.
            model = cast(SpanModel, loaded)
            self._model = model
            logger.info(f"GLiNER {self.model_name} loaded in "
                        f"{time.perf_counter() - started:.1f}s on "
                        f"{torch.get_num_threads()} CPU threads")
        return model

    # ── the port ─────────────────────────────────────────────────────────────────────────
    def extract(self, text: str, chunk_id: str) -> ExtractionResult:
        started = time.perf_counter()
        try:
            spans = self._predict(text)
        except Exception as e:                            # same contract as the LLM adapter:
            logger.error(f"GLiNER extraction failed for chunk {chunk_id}: {e}")
            return ExtractionResult(entities=[], relationships=[], chunk_id=chunk_id,
                                    extraction_model=self.extraction_model, error=str(e))
        return ExtractionResult(
            entities=self._entities(spans),
            relationships=[],                  # GLiNER has no relation head; see the docstring
            chunk_id=chunk_id,
            extraction_model=self.extraction_model,
            processing_time_ms=int((time.perf_counter() - started) * 1000),
        )

    @property
    def extraction_model(self) -> str:
        return f"gliner:{self.model_name}"

    def _predict(self, text: str) -> list[dict]:
        model = self._load()
        parts = windows(text, self.max_words, self.overlap)
        if not parts:
            return []
        labels = list(self.labels)
        if len(parts) == 1:
            return model.predict_entities(parts[0], labels, threshold=self.threshold)
        found: list[dict] = []
        for batch in model.batch_predict_entities(parts, labels, threshold=self.threshold):
            found.extend(batch)
        return found

    def _entities(self, spans: list[dict]) -> list[Entity]:
        """Spans → the project's entities: cleaned, typed, deduplicated by graph key.

        The graph keys an entity by its normalised name (`Neo4jGraphStore.entity_key`), so two
        spans that differ only in case or spacing are one entity and the best-scoring mention
        decides its type. Sorted by score so `max_entities` keeps the confident ones.
        """
        best: dict[str, tuple[float, str, str]] = {}
        for span in spans:
            name = clean_name(span.get("text", ""))
            entity_type = self.labels.get(str(span.get("label", "")).lower())
            if name is None or entity_type is None:
                continue
            score = float(span.get("score", 0.0))
            key = " ".join(name.lower().split())
            if key not in best or score > best[key][0]:
                best[key] = (score, name, entity_type)
        ranked = sorted(best.values(), key=lambda t: (-t[0], t[1]))
        if self.max_entities > 0:
            ranked = ranked[:self.max_entities]
        return [Entity(name=name, type=entity_type, confidence=round(score, 4))
                for score, name, entity_type in ranked]
