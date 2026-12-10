"""The context is what the model actually reads, and it is not always every chunk retrieved.

Measured 2026-12-10 at top_k=10: on the 30-question set **12 of 30 questions** exceeded the
4000-token budget and **13 chunks never reached the prompt**, while the cross-document set
(median 2956 estimated tokens) never came close. Nothing reported that, so a citation marker
could be resolved against a chunk the model was never shown, and the answer-level metric could
count such a chunk as "in context".
"""
from fakes import chunk as _chunk
from retrieval.context_builder import ContextBuilder


def chunk(chunk_id: str, text: str, filename: str = "f.pdf", page: int = 1):
    """The shared fake, with the two fields these tests care about overridden."""
    return _chunk(chunk_id, text=text).model_copy(
        update={"filename": filename, "page_number": page})


class TestMarkers:
    def test_markers_number_from_one_and_name_their_source(self):
        ctx = ContextBuilder().build([chunk("c1", "first"), chunk("c2", "second", "b.pdf", 7)])

        assert "[1] Source: f.pdf | Page: 1" in ctx.text
        assert "[2] Source: b.pdf | Page: 7" in ctx.text
        assert "first" in ctx.text and "second" in ctx.text

    def test_the_chunks_it_reports_are_the_chunks_the_text_holds_in_marker_order(self):
        chunks = [chunk("c1", "first"), chunk("c2", "second")]

        ctx = ContextBuilder().build(chunks)

        assert [c.chunk_id for c in ctx.chunks] == ["c1", "c2"]
        assert ctx.dropped == 0

    def test_nothing_retrieved_is_an_empty_context_and_not_an_error(self):
        ctx = ContextBuilder().build([])
        assert (ctx.text, ctx.chunks, ctx.estimated_tokens, ctx.dropped) == ("", [], 0, 0)


class TestBudget:
    def test_the_budget_is_configurable(self):
        """It was hardcoded at 4000 and nothing could change it, not even a setting."""
        wide = ContextBuilder(max_tokens=100_000).build([chunk("c", "x" * 40_000)])
        narrow = ContextBuilder(max_tokens=100).build([chunk("c", "x" * 40_000)])

        assert wide.chunks and wide.dropped == 0
        assert not narrow.chunks and narrow.dropped == 1

    def test_a_chunk_that_does_not_fit_is_dropped_and_counted(self):
        small, huge = chunk("small", "x" * 400), chunk("huge", "y" * 40_000)

        ctx = ContextBuilder(max_tokens=200).build([small, huge])

        assert [c.chunk_id for c in ctx.chunks] == ["small"]
        assert ctx.dropped == 1
        assert "y" not in ctx.text

    def test_one_oversized_chunk_does_not_end_the_context(self):
        """It used to `break`: the first chunk that did not fit discarded every chunk after it,
        however small, so one long passage could cost four short relevant ones."""
        huge = chunk("huge", "y" * 40_000)
        after = [chunk(f"c{i}", "x" * 100) for i in range(4)]

        ctx = ContextBuilder(max_tokens=200).build([huge, *after])

        assert [c.chunk_id for c in ctx.chunks] == ["c0", "c1", "c2", "c3"]
        assert ctx.dropped == 1

    def test_markers_stay_contiguous_when_a_chunk_is_dropped(self):
        """A gap would make `[n]` ambiguous: the checker indexes markers into the chunks it is
        given, so the nth marker must be the nth chunk of the context."""
        kept_a, huge, kept_b = chunk("a", "x" * 100), chunk("h", "y" * 40_000), chunk("b", "z" * 100)

        ctx = ContextBuilder(max_tokens=200).build([kept_a, huge, kept_b])

        assert [c.chunk_id for c in ctx.chunks] == ["a", "b"]
        assert "[1] Source" in ctx.text and "[2] Source" in ctx.text
        assert "[3]" not in ctx.text
        assert ctx.text.index("x" * 100) < ctx.text.index("z" * 100)

    def test_estimated_tokens_counts_only_what_is_in_the_context(self):
        ctx = ContextBuilder(max_tokens=200).build([chunk("a", "x" * 400), chunk("h", "y" * 40_000)])

        assert ctx.estimated_tokens == 100          # 400 chars // 4, and the huge one excluded
        assert ctx.estimated_tokens <= 200
