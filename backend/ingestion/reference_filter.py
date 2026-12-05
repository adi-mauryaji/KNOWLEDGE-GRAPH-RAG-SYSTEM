"""Decide whether a chunk is a bibliography entry rather than prose.

An entity extractor matches question words against entity names, so a reference list is
the worst thing to feed it: 102 of `1910.01719v1.pdf`'s 183 chunks are its bibliography,
and most of the 3132 entities that document produced are reference-list author names
(ADR-013 amendment 2, L-016). Those chunks stay in Qdrant and stay findable by dense and
BM25 search — only entity extraction skips them, so nothing becomes unretrievable.
"""

import re

# Markers that belong to a citation entry and essentially never to body prose.
_MARKERS = re.compile(
    r"\bvol\.|\bpp\.|\bno\.|\bdoi:|doi\.org|arxiv:|\[online\]|\bavailable:"
    r"|\baccessed:|\bin proc\.|\bin proceedings\b|ieee trans",
    re.IGNORECASE,
)

DEFAULT_MARKER_THRESHOLD = 3


def reference_marker_count(text: str) -> int:
    """How many citation-entry markers the text carries"""
    return len(_MARKERS.findall(text or ""))


def looks_like_reference_list(text: str, threshold: int = DEFAULT_MARKER_THRESHOLD) -> bool:
    """True when the chunk reads as citation entries rather than prose; threshold <= 0 disables.

    Counts bibliographic markers and deliberately not bracketed citation numbers: body prose
    cites works too ("keeping network structures and management simple [439]-[441]"), so
    counting brackets would drop the paper's own conclusion. Measured on `1910.01719v1.pdf`
    this flags 102 of 183 chunks, the first at chunk_index 72 with none below it, which is
    exactly where that paper's reference list begins.
    """
    if threshold <= 0:
        return False
    return reference_marker_count(text) >= threshold
