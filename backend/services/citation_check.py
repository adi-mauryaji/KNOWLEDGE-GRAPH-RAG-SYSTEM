"""The step ADR-003's query pipeline ends with: `... -> LLM -> citation check`.

`CitationService.extract_citations` maps `[n]` markers onto retrieved chunks and drops
anything outside that range, so an answer citing `[9]` over five chunks was
indistinguishable from an answer citing nothing. This module reports instead of dropping.

What it deliberately does NOT do: judge whether a cited passage actually supports the claim.
That is a faithfulness question, it needs a model, and a lexical rule dressed up as a verdict
would be worse than no verdict. `weak_support` is the one lexical signal taken, and it fires
only on ZERO content-word overlap - a wrong citation to an unrelated passage - which is why
a reworded but correct citation passes. Faithfulness proper belongs to the answer-level
metrics (ADR-003 item 9).
"""
import re
from dataclasses import asdict, dataclass, field

from core.text_match import normalise
from models.document import RetrievedChunk

_MARKER = re.compile(r"\[(\d+)\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]+")

# Enough to stop "of the" counting as shared content. Not a linguistic resource: a longer list
# would make the zero-overlap rule fire more often, which is the direction that costs trust.
_STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have he her his
how i if in into is it its may might more most no nor not of on or our out over said she
should so some such than that the their then there these they this those to too was we were
what when where which while who whom why will with would you your
""".split())

# A sentence below this many content words is a connective or a heading, not a claim worth
# demanding a citation for ("In short.", "Two results follow.").
_CLAIM_WORDS = 4


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(normalise(text)) if w not in _STOPWORDS and len(w) > 1}


@dataclass(frozen=True)
class CitationReport:
    """What the answer's citations turned out to be."""

    markers: list[int] = field(default_factory=list)          # every marker, in the order written
    valid: list[int] = field(default_factory=list)            # resolve to a retrieved chunk
    out_of_range: list[int] = field(default_factory=list)     # resolve to nothing: invented
    weak_support: list[int] = field(default_factory=list)     # cited chunk shares no content word
    uncited_sentences: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Citation integrity only. A refusal cites nothing and is fine; an invented marker is not."""
        return not self.out_of_range and not self.weak_support

    def as_payload(self) -> dict:
        """The wire shape, in ONE place (ADR-045).

        `ok` is a property, so `asdict()` alone silently drops the field a caller reads
        first. Both /chat and /chat/stream go through here rather than each remembering
        that - two endpoints spelling out one report is two chances to disagree about
        whether a question's citations were sound.
        """
        return {**asdict(self), "ok": self.ok}


class CitationChecker:

    def check(self, answer: str, retrieved_chunks: list[RetrievedChunk]) -> CitationReport:
        markers = [int(m) for m in _MARKER.findall(answer)]
        in_range = {n for n in markers if 1 <= n <= len(retrieved_chunks)}
        out_of_range = sorted({n for n in markers if n not in in_range})

        # Each marker is judged against every sentence that cites it: a marker is weak only when
        # NONE of its citing sentences shares a content word with the chunk. Conservative on
        # purpose - one supported use is enough to clear it.
        cited_in: dict[int, list[str]] = {}
        uncited: list[str] = []
        for sentence in _SENTENCE_END.split(answer.strip()):
            if not sentence.strip():
                continue
            here = [int(m) for m in _MARKER.findall(sentence)]
            if here:
                for n in here:
                    cited_in.setdefault(n, []).append(sentence)
            elif len(_content_words(sentence)) >= _CLAIM_WORDS:
                uncited.append(sentence.strip())

        weak = []
        for n in sorted(in_range):
            chunk_words = _content_words(retrieved_chunks[n - 1].text)
            if all(not (_content_words(s) & chunk_words) for s in cited_in.get(n, [])):
                weak.append(n)

        return CitationReport(
            markers=markers, valid=sorted(in_range), out_of_range=out_of_range,
            weak_support=weak, uncited_sentences=uncited,
        )
