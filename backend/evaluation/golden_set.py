"""The golden set: questions plus the passages that should answer them.

It lives in the repo (`evaluation/golden_set.json`) so a retrieval change can be judged on numbers
instead of impressions. A passage is named by what it contains, not by chunk id, because chunk ids
are new on every re-ingestion; `chunk_id` and `doc_id` are there for a pinned corpus.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.document import RetrievedChunk

_WHITESPACE = re.compile(r"\s+")
_LINE_BREAK_HYPHEN = re.compile(r"(?<=\w)-\s+")  # "infrastruc-\nture" in a PDF is one word
_TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                            "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " "})

DEFAULT_PATH = Path(__file__).with_name("golden_set.json")
EXAMPLE_PATH = Path(__file__).with_name("golden_set.example.json")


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


class Expectation(BaseModel):
    """One passage that answers the question. Every field given has to match the chunk."""
    model_config = ConfigDict(extra="forbid")

    chunk_id: str | None = None
    doc_id: str | None = None
    filename: str | None = None
    page: int | None = None
    must_contain: list[str] = Field(default_factory=list)  # every phrase has to appear in the chunk

    @model_validator(mode="after")
    def _at_least_one_condition(self) -> Expectation:
        if not any(c is not None for c in (self.chunk_id, self.doc_id, self.filename, self.page)) \
                and not self.must_contain:
            raise ValueError("an expectation needs one of chunk_id, doc_id, filename, page, must_contain")
        return self

    def matches(self, chunk: RetrievedChunk) -> bool:
        if self.chunk_id is not None and chunk.chunk_id != self.chunk_id:
            return False
        if self.doc_id is not None and chunk.doc_id != self.doc_id:
            return False
        if self.filename is not None and normalise(self.filename) != normalise(chunk.filename):
            return False
        if self.page is not None and chunk.page_number != self.page:
            return False
        text = normalise(chunk.text)
        return all(normalise(phrase) in text for phrase in self.must_contain)

    def describe(self) -> str:
        parts = [p for p in (self.chunk_id, self.doc_id, self.filename) if p]
        if self.page is not None:
            parts.append(f"page {self.page}")
        parts += [f'"{phrase}"' for phrase in self.must_contain]
        return " · ".join(parts)


class GoldenQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    relevant: list[Expectation] = Field(min_length=1)
    doc_ids: list[str] | None = None  # scopes the retrievers, like the chat request's document filter
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None

    @property
    def expectation_documents(self) -> list[str | None]:
        """Per expectation, the document it names: doc_id, else filename, else unknown.

        connection@k needs to know how many documents an answer spans. doc_id comes first
        because it is exact; filename is normalised so `Paper.PDF` and `paper.pdf` are one
        document. An expectation naming neither is unknown, not its own document.
        """
        return [e.doc_id or (normalise(e.filename) if e.filename else None)
                for e in self.relevant]

    def spans_documents(self) -> int:
        """How many distinct documents this question's expectations name."""
        return len({d for d in self.expectation_documents if d is not None})

    def match_ranking(self, chunks: Sequence[RetrievedChunk]) -> list[frozenset[int]]:
        """Per rank, the expectations that chunk satisfies: the input to metrics.score_ranking."""
        return [frozenset(i for i, e in enumerate(self.relevant) if e.matches(chunk)) for chunk in chunks]


class GoldenSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "golden set"
    tenant_id: str | None = None  # None: the configured DEFAULT_TENANT_ID
    notes: str | None = None
    questions: list[GoldenQuestion] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_question_ids(self) -> GoldenSet:
        ids = [q.id for q in self.questions]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate question ids: {', '.join(duplicates)}")
        return self

    @classmethod
    def load(cls, path: str | Path) -> GoldenSet:
        """Validation errors name the question and field, so a typo is obvious."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
