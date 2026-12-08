import re
from dataclasses import dataclass

# PDF text extraction emits a control character wherever a glyph had no Unicode mapping.
# Measured on the corpus: \x02 stood for x (multiplication), \x00 for minus, \x94 for a
# comma, \x10/\x11 for tall brackets. They are never meaningful text, and NUL in particular
# a Postgres text column refuses outright. C0 minus tab/newline/CR, DEL, and C1.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]+")

@dataclass
class CleaningConfig:
    remove_headers: bool = True
    remove_footers: bool = True
    normalize_whitespace: bool = True
    min_line_length: int = 20

class TextCleaner:
    def __init__(self, config: CleaningConfig = None):
        self.config = config or CleaningConfig()

    def clean(self, text: str) -> str:
        text = self._strip_control_chars(text)
        if self.config.normalize_whitespace:
            text = self._normalize_whitespace(text)
        if self.config.remove_headers:
            text = self._remove_headers_footers(text)
        text = self._remove_artifacts(text)
        return text.strip()
    
    def _strip_control_chars(self, text: str) -> str:
        """A space, not nothing: the dropped glyph stood between two tokens ("10x more"),
        so deleting it would weld them together ("10more")."""
        return _CONTROL.sub(" ", text)

    def _normalize_whitespace(self, text: str) -> str:
        text = re.sub(r' {2,}', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text
    
    def _remove_headers_footers(self, text: str) -> str:
        lines = text.split('\n')
        cleaned = []
        for line in lines:
            stripped = line.strip()
            if len(stripped) < self.config.min_line_length:
                if not re.match(r'^[\d\s\-–—|/\\]+$', stripped):
                    cleaned.append(line)
            else:
                cleaned.append(line)
        return '\n'.join(cleaned)
    
    def _remove_artifacts(self, text: str) -> str:
        text = re.sub(r'Page\s+\d+\s+of\s+\d+', '', text, flags=re.IGNORECASE)
        text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'[_\-=]{5,}', '', text)
        return text
    

