"""Two real corpus documents failed the chunk stage; these are the cases they failed on.

chinchilla.pdf carried 22 NUL bytes (plus 62 other unmapped glyphs) that Postgres refuses
in a text column. llama.pdf numbers its pages in roman, and int("I") raises.
"""
import pytest
from ingestion.text_cleaner import TextCleaner
from ingestion.pdf_loader import page_number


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


class TestPageNumber:
    """llama.pdf labels its body 1..16 and its appendix I..XI, so a label that is not a
    plain number must not be read as a number: page "I" and page "1" would collide."""

    @pytest.mark.parametrize("label,expected", [("1", 1), ("27", 27), (" 12 ", 12)])
    def test_an_arabic_label_is_the_page_number(self, label, expected):
        assert page_number(label, physical=99) == expected

    @pytest.mark.parametrize("label", ["I", "XI", "iv", "A-1", "3-4", "ES", "fig", None, "", "   "])
    def test_any_other_label_falls_back_to_the_physical_page(self, label):
        assert page_number(label, physical=17) == 17

    def test_a_roman_label_is_not_read_as_its_numeral(self):
        # llama.pdf appendix page I is the 17th page of the file, not page 1
        assert page_number("I", physical=17) == 17

    def test_no_physical_position_means_no_page(self):
        assert page_number("I") == 0
        assert page_number(None) == 0

    def test_an_integer_label_is_accepted(self):
        assert page_number(7, physical=99) == 7
