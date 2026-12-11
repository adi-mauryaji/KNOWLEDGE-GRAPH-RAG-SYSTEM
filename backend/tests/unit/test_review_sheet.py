"""The review sheet is only useful if it reviews what ships and renders every expectation shape.

Both failures would be silent: a sheet built from a primitive row would describe retrieval the
project does not run, and an expectation shape the renderer cannot read would raise mid-file or,
worse, be skipped - and the one question whose shape is unusual (`q16`, a raw `doc_id`) is
exactly the one the ROADMAP flags as fragile.
"""
import pytest

from evaluation.review_sheet import QuestionView, expectation_line, shipped_row


def view(**kw) -> QuestionView:
    base = dict(id="x01", question="q?", tags=[], notes="", expectations=[],
                found_indices=set(), max_k=10, in_context=None, cited=None, uncited=[],
                refused=None, control=False, answer="", fragile={}, evidence={})
    return QuestionView(**{**base, **kw})


def test_the_sheet_reviews_the_reranked_row_that_ships():
    run = {"strategies": [{"strategy": "vector"}, {"strategy": "fused(k=60)"},
                          {"strategy": "fused(k=60)+cite(0.25)+rerank"}]}
    assert shipped_row(run)["strategy"] == "fused(k=60)+cite(0.25)+rerank"


def test_a_run_without_a_reranked_row_is_refused_rather_than_reviewed():
    """Silently reviewing the fused row would describe a pipeline that is not the product."""
    with pytest.raises(SystemExit):
        shipped_row({"strategies": [{"strategy": "vector"}, {"strategy": "fused(k=60)"}]})


def test_every_expectation_shape_in_both_golden_sets_renders():
    v = view(found_indices={0}, max_k=30)
    named = {"filename": "chevron-v-nrdc-1984.pdf", "must_contain": ["permissible construction"]}
    assert "`chevron-v-nrdc-1984.pdf`" in expectation_line(0, named, v)
    assert "reached within top 30" in expectation_line(0, named, v)

    # q16: a raw doc_id, which a re-upload changes (ROADMAP)
    by_id = {"doc_id": "01a25ec2", "page": 12, "must_contain": ["three broad areas"]}
    line = expectation_line(0, by_id, v)
    assert "doc_id 01a25ec2 p.12" in line

    # q17: the control question names no document, because its phrase is in none
    control = {"must_contain": ["denoising diffusion probabilistic model"]}
    assert "any document" in expectation_line(0, control, v)


def test_a_fragile_expectation_is_flagged_with_the_runs_that_disagreed():
    """ADR-030's output is only useful if it lands where the reviewer is already reading.

    The flag is keyed on `Expectation.describe()`, the same string the rescore files store, so
    this also pins that the sheet calls the real implementation instead of reproducing it.
    """
    exp = {"filename": "chinchilla.pdf", "must_contain": ["scaled in equal proportions"]}
    described = 'chinchilla.pdf · "scaled in equal proportions"'
    v = view(found_indices={0}, max_k=30,
             fragile={described: ["corpus", "slotsA", "slotsB"]})

    line = expectation_line(0, exp, v)

    assert "FRAGILE (ADR-030)" in line
    assert "in 3 run(s) (corpus, slotsA, slotsB)" in line


def test_the_two_passages_are_shown_side_by_side_when_a_run_recorded_them():
    """A count says the standards disagree; only the text says which one is wrong."""
    exp = {"filename": "bert.pdf", "must_contain": ["task #2"]}
    described = 'bert.pdf · "task #2"'
    v = view(found_indices={0}, fragile={described: ["corpus"]},
             evidence={described: {"chosen_marker": 7, "chosen_text": "mostly about masked LM",
                                   "credited_marker": 1, "credited_text": "explains NSP itself"}})

    line = expectation_line(0, exp, v)

    assert "THIS EXPECTATION names, at marker [7]" in line and "masked LM" in line
    assert "ANSWER credited, at marker [1]" in line and "explains NSP itself" in line


def test_an_expectation_no_run_disagreed_about_carries_no_flag():
    exp = {"filename": "chinchilla.pdf", "must_contain": ["scaled in equal proportions"]}
    assert "FRAGILE" not in expectation_line(0, exp, view(found_indices={0}))


def test_an_expectation_retrieval_missed_is_marked_not_reached():
    v = view(found_indices={0}, max_k=10)
    missed = {"filename": "loper-bright-v-raimondo-2024.pdf", "must_contain": ["Chevron is overruled"]}
    assert "**NOT reached**" in expectation_line(1, missed, v)
