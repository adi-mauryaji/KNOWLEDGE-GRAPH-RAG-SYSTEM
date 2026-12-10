"""The citation check that ADR-003's query pipeline ends with: `LLM -> citation check`.

Until now `CitationService.extract_citations` mapped `[n]` markers onto retrieved chunks and
silently dropped any marker outside that range, so an answer citing `[9]` over five chunks
looked exactly like an answer citing nothing. That is the hole these tests close.
"""
from fakes import chunk
from services.citation_check import CitationChecker

CHUNKS = [
    chunk("c1", text="Scaling laws relate model size to the number of training tokens."),
    chunk("c2", text="The compute-optimal budget trains a smaller model on far more data."),
]


class TestCitationChecker:

    def setup_method(self):
        self.checker = CitationChecker()

    def test_marker_past_the_retrieved_chunks_is_reported(self):
        """The bug: `[9]` over two chunks used to vanish instead of being flagged."""
        report = self.checker.check("Model size follows the data budget [9].", CHUNKS)

        assert report.out_of_range == [9]
        assert report.valid == []
        assert report.ok is False

    def test_valid_markers_are_listed_once_and_in_order(self):
        report = self.checker.check(
            "The compute-optimal budget trains a smaller model on more data [2][1], "
            "and scaling laws relate model size to training tokens [1].", CHUNKS)

        assert report.valid == [1, 2]
        assert report.out_of_range == []
        assert report.ok is True

    def test_a_citation_whose_chunk_shares_no_content_word_is_weak(self):
        """Deliberately conservative: it fires only on ZERO content-word overlap."""
        report = self.checker.check("Dogs enjoy swimming in warm lakes [1].", CHUNKS)

        assert report.weak_support == [1]
        assert report.ok is False

    def test_a_paraphrase_that_shares_content_words_is_not_weak(self):
        """The guard against a false-positive-prone heuristic: rewording must pass."""
        report = self.checker.check(
            "A compute-optimal budget favours a smaller model trained on more data [2].", CHUNKS)

        assert report.weak_support == []
        assert report.ok is True

    def test_a_claim_with_no_marker_is_reported_as_uncited(self):
        report = self.checker.check(
            "Scaling laws relate model size to training tokens. "
            "The compute-optimal budget trains smaller models [2].", CHUNKS)

        assert len(report.uncited_sentences) == 1
        assert report.uncited_sentences[0].startswith("Scaling laws relate")

    def test_a_refusal_cites_nothing_and_breaks_no_rule(self):
        """`ok` is about citation integrity, not about coverage, so a refusal passes."""
        report = self.checker.check(
            "I don't have enough information to answer this question from the provided documents.",
            CHUNKS)

        assert report.out_of_range == []
        assert report.weak_support == []
        assert report.ok is True

    def test_no_chunks_makes_every_marker_out_of_range(self):
        report = self.checker.check("Something was found [1].", [])

        assert report.out_of_range == [1]
        assert report.ok is False
