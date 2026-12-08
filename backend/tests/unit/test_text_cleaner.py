"""Three corpus documents carried NUL bytes that Postgres refuses in a text column, which
failed their chunk stage: chinchilla.pdf alone had 22, among 84 unmapped glyphs.
"""
import pytest
from ingestion.text_cleaner import TextCleaner


class TestControlCharacters:

    def setup_method(self):
        self.cleaner = TextCleaner()

    def test_nul_is_removed(self):
        # the byte Postgres refuses outright: "log L - log L" in chinchilla.pdf
        assert "\x00" not in self.cleaner.clean("A long enough line of text\x00with a NUL in it")

    def test_unmapped_glyph_does_not_weld_its_neighbours(self):
        # \x02 is a multiplication sign with no Unicode mapping: "4x more more data"
        cleaned = self.cleaner.clean("but with 70B parameters and 4\x02more more data here")
        assert "4 more" in cleaned
        assert "4more" not in cleaned

    @pytest.mark.parametrize("ch", ["\x00", "\x01", "\x02", "\x10", "\x11", "\x18", "\x7f", "\x94"])
    def test_every_measured_control_character_goes(self, ch):
        cleaned = self.cleaner.clean(f"a sufficiently long sentence{ch}carrying one bad glyph")
        assert ch not in cleaned

    def test_tab_newline_and_return_survive(self):
        cleaned = self.cleaner.clean("first line of a paragraph long enough\n\tsecond line also long")
        assert "\n" in cleaned
        assert "\t" in cleaned

    def test_ordinary_text_is_untouched_by_the_strip(self):
        text = "Chinchilla uses the same compute budget as Gopher but with 70B parameters."
        assert self.cleaner._strip_control_chars(text) == text

    def test_a_replacement_space_is_collapsed_not_doubled(self):
        # the strip runs before whitespace normalisation, so it cannot leave a double space
        cleaned = self.cleaner.clean("a line that is comfortably long \x02 and continues onward")
        assert "  " not in cleaned
