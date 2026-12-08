"""connection@k: a cross-document answer is either assembled or it is not.

The metric exists because recall@k reported golden set v2's q29 as 0.50 when the ranking had
found one of the two documents the answer needs - which reads as half credit for a total
failure. These tests pin the "never half" property and the None-when-not-applicable rule.
"""
import pytest

from evaluation.golden_set import Expectation, GoldenQuestion
from evaluation.metrics import connection_score

A, B = "a.pdf", "b.pdf"


def q(*docs: str | None) -> GoldenQuestion:
    return GoldenQuestion(
        id="q", question="?",
        relevant=[Expectation(filename=d, must_contain=["x"]) if d else Expectation(must_contain=["x"])
                  for d in docs])


def test_none_when_the_question_names_one_document() -> None:
    assert connection_score([frozenset({0})], [A], k=1) is None


def test_none_when_no_expectation_names_a_document() -> None:
    assert connection_score([frozenset({0}), frozenset({1})], [None, None], k=2) is None


def test_one_when_every_document_is_reached() -> None:
    matches = [frozenset({0}), frozenset({1})]
    assert connection_score(matches, [A, B], k=2) == 1.0


def test_zero_when_only_one_document_is_reached_even_if_recall_is_half() -> None:
    """The case this metric was written for: recall@2 would be 0.50 here."""
    matches = [frozenset({0}), frozenset()]
    assert connection_score(matches, [A, B], k=2) == 0.0


def test_cutoff_is_respected() -> None:
    matches = [frozenset({0}), frozenset(), frozenset({1})]
    assert connection_score(matches, [A, B], k=2) == 0.0
    assert connection_score(matches, [A, B], k=3) == 1.0


def test_two_expectations_in_the_same_document_count_as_one_document() -> None:
    """Finding both halves inside one document is not a connection across two."""
    assert connection_score([frozenset({0}), frozenset({1})], [A, A], k=2) is None


def test_unknown_expectations_are_ignored_not_counted_as_a_document() -> None:
    matches = [frozenset({0}), frozenset({1})]
    assert connection_score(matches, [A, B, None], k=2) == 1.0


def test_reaching_a_document_through_any_of_its_expectations_counts() -> None:
    matches = [frozenset({0}), frozenset({2})]  # expectation 1 never found, same doc as 2
    assert connection_score(matches, [A, B, B], k=2) == 1.0


def test_empty_ranking_scores_zero_not_none() -> None:
    assert connection_score([], [A, B], k=5) == 0.0


def test_k_must_be_at_least_one() -> None:
    with pytest.raises(ValueError, match="cutoff k must be at least 1"):
        connection_score([frozenset({0})], [A, B], k=0)


def test_expectation_documents_prefers_doc_id_and_normalises_filename() -> None:
    question = GoldenQuestion(id="q", question="?", relevant=[
        Expectation(doc_id="D1", filename="ignored.pdf", must_contain=["x"]),
        Expectation(filename="Paper.PDF", must_contain=["x"]),
        Expectation(must_contain=["x"]),
    ])
    assert question.expectation_documents == ["D1", "paper.pdf", None]
    assert question.spans_documents() == 2


def test_filename_case_does_not_split_one_document_in_two() -> None:
    question = GoldenQuestion(id="q", question="?", relevant=[
        Expectation(filename="Paper.PDF", must_contain=["x"]),
        Expectation(filename="paper.pdf", must_contain=["y"]),
    ])
    assert question.spans_documents() == 1
    assert connection_score([frozenset({0}), frozenset({1})],
                            question.expectation_documents, k=2) is None
