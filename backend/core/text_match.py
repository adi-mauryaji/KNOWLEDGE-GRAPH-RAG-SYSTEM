"""Folding text so two spellings of the same passage compare equal.

Moved here from `evaluation/golden_set.py` when the citation check needed the same fold:
evaluation imports production, so production must not import evaluation. One definition,
two callers. This is a COMPARISON fold - it never rewrites stored text, which is
`ingestion.text_cleaner.TextCleaner`'s separate job.
"""
import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")
_LINE_BREAK_HYPHEN = re.compile(r"(?<=\w)-\s+")  # "infrastruc-\nture" in a PDF is one word
_TYPOGRAPHY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                             "–": "-", "—": "-", "−": "-", " ": " "})


def normalise(text: str) -> str:
    """Fold what PDF extraction does to text, so a phrase typed by hand still matches the chunk.

    A real paper's chunks hold ligatures (241 `fi` + 21 `fl` in the corpus this was measured on),
    curly quotes, en-dashes and words split by a line-end hyphen (`infrastruc-\nture`). Someone
    writing a golden question types plain ASCII, so without this every one of those is a silent
    miss that reads like a retrieval failure. Both sides go through the same function.
    NFKC maps the ligatures; the rest is explicit. A genuinely hyphenated word split at a line end
    (`state-\nof-the-art`) still will not match a phrase typed with its hyphens.
    """
    folded = unicodedata.normalize("NFKC", text).translate(_TYPOGRAPHY)
    folded = _LINE_BREAK_HYPHEN.sub("", folded)
    return _WHITESPACE.sub(" ", folded).strip().lower()
