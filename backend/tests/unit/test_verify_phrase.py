"""Checking a golden-set phrase before it becomes an expectation (ADR-031).

The reporting is what is pinned here. `look` reads Postgres and is exercised by using the
tool; `report` is the part that has to say the right thing, because a phrase no chunk contains
is an expectation that can never match, and retrieval would be blamed for the phrasing.
"""
from evaluation.verify_phrase import TAIL, report


def hit(share: float, page: int = 4, chars: int = 1000) -> dict:
    return {"chunk_id": "01a25ec3-aaaa", "page": page, "chars": chars,
            "at": int(share * chars), "share": share, "context": "...surrounding text..."}


def test_a_phrase_no_chunk_contains_fails_loudly(capsys):
    code = report("bert.pdf", "a phrase the paper never uses", [])

    out = capsys.readouterr().out
    assert code == 1, "an expectation on it could never match"
    assert "NO CHUNK" in out and "can never match" in out


def test_one_match_reports_where_it_sits(capsys):
    assert report("bert.pdf", "a phrase", [hit(0.12)]) == 0

    out = capsys.readouterr().out
    assert "1 chunk(s)" in out and "12% in" in out
    assert "NEAR THE END" not in out


def test_several_matches_warn_that_cited_depends_on_which_one(capsys):
    """`x08`'s shape: two chunks of one paper stating the same result."""
    report("chinchilla.pdf", "scaled in equal proportions", [hit(0.58), hit(0.98, page=8)])

    out = capsys.readouterr().out
    assert "2 chunk(s)" in out
    assert "will depend on WHICH one the answer credits" in out
    assert "NEAR THE END" in out, "the 98% hit is flagged"


def test_the_output_says_position_alone_does_not_settle_it(capsys):
    """The tool must not imply its own flag would have caught the defect it was built for:
    `x09`'s heading sits 66% in, below any threshold worth setting."""
    report("bert.pdf", "a phrase", [hit(0.66)])

    out = capsys.readouterr().out
    assert "NEAR THE END" not in out, "0.66 is below the hint's threshold, and that is the point"
    assert "position alone does not settle it" in out
    assert "66% in" in out and TAIL > 0.66
