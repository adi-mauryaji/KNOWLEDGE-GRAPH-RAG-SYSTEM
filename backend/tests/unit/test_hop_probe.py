"""The hop probe's verdict, which is the whole point of the tool: did the second hop do anything?

Measured on the real corpus (ADR-033): for `h01-olmstead-to-smith` it did not, because the
dense seeds already included a document one hop from the far one. These pin the reading of
that, so a future change to the expansion cannot quietly turn "changed nothing" into a pass.
"""
from __future__ import annotations

from evaluation.hop_probe import by_document, identical, verdict
from models.document import RetrievedChunk


def chunk(chunk_id: str, doc_id: str = "d1", page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, doc_id=doc_id, text="t", filename=f"{doc_id}.pdf",
                          page_number=page, score=0.0, source="vector")


def test_identical_lists_are_called_out_as_the_second_hop_earning_nothing():
    one = [chunk("a"), chunk("b")]
    two = [chunk("a"), chunk("b")]

    assert identical(one, two)
    assert "SECOND HOP CHANGES NOTHING" in verdict(one, two)


def test_reordering_is_not_identical_because_rank_is_what_the_expansion_returns():
    """Same chunks in a different order is a different ranked list, and fusion reads rank."""
    assert not identical([chunk("a"), chunk("b")], [chunk("b"), chunk("a")])


def test_an_added_chunk_is_counted_and_the_verdict_refuses_to_call_it_an_improvement():
    """Reaching more is not retrieving better - ADR-021's distinction, and recall's question."""
    out = verdict([chunk("a")], [chunk("a"), chunk("b")])

    assert "adds 1 chunk(s)" in out
    assert "Whether that helps is recall's question" in out


def test_pages_are_grouped_per_document_in_the_expansions_own_order():
    """Insertion order is the expansion's round-robin, so the first document listed is its best."""
    chunks = [chunk("a", "d2", 7), chunk("b", "d1", 3), chunk("c", "d2", 9)]

    grouped = by_document(chunks, {"d1": "one.pdf", "d2": "two.pdf"})

    assert list(grouped) == ["two.pdf", "one.pdf"], "d2 came first and stays first"
    assert grouped == {"two.pdf": [7, 9], "one.pdf": [3]}


def test_a_document_the_repository_does_not_name_is_shown_by_its_id_not_dropped():
    """A chunk whose document is missing from Postgres is a finding, not something to hide."""
    assert by_document([chunk("a", "ghost", 2)], {}) == {"ghost": [2]}
