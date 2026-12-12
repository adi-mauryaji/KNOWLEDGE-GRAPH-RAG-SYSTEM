"""The local extractor's contract, with no model and no network (ADR-042).

Everything here is about what reaches the graph: a span GLiNER marked is not yet an entity
name, two spellings of one name are one entity, and a failure must look like the LLM
adapter's failure (empty result with `error` set) rather than an exception the worker eats.
"""
import pytest

from graph.gliner_extractor import (DEFAULT_LABELS, GLiNERExtractor, clean_name, windows)


class FakeModel:
    """Stands in for GLiNER: records what it was asked and returns prepared spans."""

    def __init__(self, spans, error: Exception | None = None):
        self.spans = spans
        self.error = error
        self.calls: list[tuple[str, list[str], float]] = []
        self.batches: list[list[str]] = []

    def predict_entities(self, text, labels, threshold=0.5):
        if self.error:
            raise self.error
        self.calls.append((text, list(labels), threshold))
        return list(self.spans)

    def batch_predict_entities(self, texts, labels, threshold=0.5):
        if self.error:
            raise self.error
        self.batches.append(list(texts))
        return [list(self.spans) for _ in texts]


def extractor(spans=(), error=None, threshold: float = 0.5, max_words: int = 10,
              overlap: int = 2, max_entities: int = 0) -> GLiNERExtractor:
    """A GLiNERExtractor with the model already in place, so nothing loads."""
    x = GLiNERExtractor(model_name="fake/model", threshold=threshold, max_words=max_words,
                        overlap=overlap, max_entities=max_entities, threads=0,
                        labels=DEFAULT_LABELS)
    x._model = FakeModel(list(spans), error)
    return x


def fake(x: GLiNERExtractor) -> FakeModel:
    """The stand-in model, typed, so a test can read what it was asked."""
    assert isinstance(x._model, FakeModel)
    return x._model


def span(text, label, score=0.9):
    return {"text": text, "label": label, "score": score}


class TestCleanName:

    @pytest.mark.parametrize("raw,expected", [
        ("BERT", "BERT"),
        ("  Stanford University  ", "Stanford University"),
        ("(RAPTOR)", "RAPTOR"),
        ("BERT,", "BERT"),
        ("Katz v.\nUnited States", "Katz v. United States"),   # the PDF's line break
    ])
    def test_kept(self, raw, expected):
        assert clean_name(raw) == expected

    @pytest.mark.parametrize("raw", [
        "", " ", "a", "[", "42", "2026", "...",
        "the model was trained on a very large corpus of text",   # a clause, not a name
        "x" * 101,
    ])
    def test_rejected(self, raw):
        """A name the graph can never match is worse than no name: it is a key a question
        has to miss, and it inflates the MENTIONS the graph retriever scores on."""
        assert clean_name(raw) is None


class TestWindows:

    def test_short_text_is_one_window(self):
        assert windows("one two three", 10, 2) == ["one two three"]

    def test_empty_text_is_no_window(self):
        assert windows("   ", 10, 2) == []

    def test_long_text_is_windowed_with_overlap(self):
        text = " ".join(str(i) for i in range(25))
        parts = windows(text, 10, 2)
        assert [len(p.split()) for p in parts] == [10, 10, 9, 1]   # 25 words, step 8
        assert parts[0].split()[-2:] == parts[1].split()[:2]      # the overlap is real
        assert " ".join(parts[0].split()[:8]) in text

    def test_every_word_survives_windowing(self):
        text = " ".join(f"w{i}" for i in range(37))
        seen = {w for part in windows(text, 10, 3) for w in part.split()}
        assert seen == set(text.split())


class TestExtract:

    def test_spans_become_typed_entities(self):
        x = extractor([span("BERT", "technology"), span("Stanford University", "organization")])
        result = x.extract("BERT at Stanford University", "chunk-1")

        assert [(e.name, e.type) for e in result.entities] == [
            ("BERT", "Technology"), ("Stanford University", "Organization")]
        assert result.chunk_id == "chunk-1"
        assert result.extraction_model == "gliner:fake/model"
        assert result.error is None
        assert result.processing_time_ms is not None

    def test_relationships_are_always_empty(self):
        """GLiNER has no relation head. The adapter says so instead of inventing edges."""
        x = extractor([span("BERT", "technology"), span("Google", "organization")])
        assert x.extract("BERT by Google", "c") .relationships == []

    def test_unknown_label_is_dropped(self):
        x = extractor([span("BERT", "technology"), span("Tuesday", "date")])
        assert [e.name for e in x.extract("t", "c").entities] == ["BERT"]

    def test_same_name_twice_is_one_entity_with_the_best_score(self):
        """The graph keys an entity by its normalised name, so "BERT" and "bert" are one node
        and the type of the confident mention wins."""
        x = extractor([span("BERT", "concept", 0.55), span("bert", "technology", 0.95)])
        entities = x.extract("t", "c").entities

        assert len(entities) == 1
        assert (entities[0].name, entities[0].type, entities[0].confidence) == \
               ("bert", "Technology", 0.95)

    def test_entities_are_ranked_by_score_and_capped(self):
        spans = [span(name, "concept", score) for name, score in
                 [("alpha", 0.6), ("beta", 0.9), ("gamma", 0.7)]]
        x = extractor(spans, max_entities=2)
        assert [e.name for e in x.extract("t", "c").entities] == ["beta", "gamma"]

    def test_cap_of_zero_keeps_everything(self):
        spans = [span(f"name{i}", "concept", 0.5 + i / 100) for i in range(30)]
        assert len(extractor(spans, max_entities=0).extract("t", "c").entities) == 30

    def test_long_text_goes_through_the_batch_path(self):
        x = extractor([span("BERT", "technology")], max_words=10, overlap=2)
        text = " ".join(f"w{i}" for i in range(25))
        result = x.extract(text, "c")

        assert fake(x).batches and len(fake(x).batches[0]) == 4
        assert [e.name for e in result.entities] == ["BERT"]   # one entity, not four

    def test_threshold_and_labels_reach_the_model(self):
        x = extractor([], threshold=0.73)
        x.extract("short text", "c")
        _text, labels, threshold = fake(x).calls[0]

        assert threshold == 0.73
        assert labels == list(DEFAULT_LABELS)

    def test_a_model_failure_is_an_empty_result_with_an_error(self):
        """Same contract as the LLM adapter: the worker must be able to tell a failed chunk
        from a chunk with nothing in it, which is the confusion L-016 came from."""
        x = extractor(error=RuntimeError("out of memory"))
        result = x.extract("text", "chunk-9")

        assert result.entities == [] and result.relationships == []
        assert result.error == "out of memory"
        assert result.chunk_id == "chunk-9"

    def test_empty_text_asks_the_model_nothing(self):
        x = extractor([span("BERT", "technology")])
        assert x.extract("   ", "c").entities == []
        assert fake(x).calls == [] and fake(x).batches == []


class TestWindowsCountTheModelsWords:
    """A window is measured in GLiNER's words, not Python's: the model splits punctuation
    off, so whitespace counting lets a chunk past `max_len` and the model truncates it."""

    def test_punctuation_counts_as_a_word(self):
        text = "U.S. v. Jones, 565 U. S. 400 (2012), held that..."
        assert len(text.split()) == 10          # Python sees ten
        assert len(windows(text, 10, 2)) > 1    # GLiNER sees more, so this windows

    def test_a_window_is_a_verbatim_slice(self):
        text = "Katz v. United States. " * 20
        for part in windows(text, 12, 2):
            assert part in text                 # never a re-joined "U . S ." reconstruction
