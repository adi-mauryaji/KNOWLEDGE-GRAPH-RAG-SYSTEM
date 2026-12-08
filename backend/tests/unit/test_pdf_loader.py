"""A PDF page label is not a locator, which is why the loader numbers pages by position.

llama.pdf numbers its appendix in roman and int("I") raised; bert.pdf labels 1..11 then
restarts 1..5, so "page 1" names two different pages. Both are real corpus documents, and
these cases need them, so each test skips when the corpus PDF is not on disk - `pdf/` is
gitignored and fetched by `evaluation/corpus/fetch.py`.
"""
from pathlib import Path

import pytest

from ingestion.pdf_loader import PDFLoader

CORPUS = Path(__file__).resolve().parents[2] / "evaluation" / "corpus" / "pdf"


def load(name: str):
    path = CORPUS / name
    if not path.exists():
        pytest.skip(f"{name} not fetched; run evaluation/corpus/fetch.py")
    return PDFLoader().load(str(path), "test")


def test_pages_are_numbered_by_position() -> None:
    docs = load("llama.pdf")
    assert [d.metadata["page_index"] for d in docs] == list(range(1, len(docs) + 1))


def test_position_is_recorded_even_where_the_label_disagrees() -> None:
    """llama.pdf prints 1..16 then I..XI; the position runs straight through."""
    docs = load("llama.pdf")
    assert [d.metadata.get("page_label") for d in docs][-1] == "XI"
    assert docs[-1].metadata["page_index"] == len(docs)


def test_a_repeating_label_still_gets_a_unique_position() -> None:
    """bert.pdf restarts its numbering for the appendix, so the label is not unique."""
    docs = load("bert.pdf")
    labels = [d.metadata.get("page_label") for d in docs]
    indexes = [d.metadata["page_index"] for d in docs]
    assert len(set(labels)) < len(labels)
    assert len(set(indexes)) == len(indexes)
