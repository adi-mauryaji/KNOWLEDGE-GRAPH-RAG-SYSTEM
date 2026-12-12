"""The eval harness itself: the metrics, the golden set's matching, and one scored run on fakes."""
import json

import pytest
from pydantic import ValidationError

from evaluation.golden_set import EXAMPLE_PATH, Expectation, GoldenQuestion, GoldenSet
from evaluation.harness import evaluate
from evaluation.metrics import CutoffScore, macro_average, score_ranking
from evaluation.report import as_json, format_document_reach, format_misses, format_table
from evaluation.strategies import Knobs
from fakes import FakeGraphSearch, FakeVectorIndex, chunk
from models.document import RetrievedChunk

EMPTY, FIRST, BOTH = frozenset(), frozenset({0}), frozenset({0, 1})


# --- metrics ---------------------------------------------------------------

def test_recall_counts_distinct_passages_and_mrr_uses_the_first_hit():
    score = score_ranking([EMPTY, FIRST, FIRST], expected=2, k=3)

    assert score.recall == 0.5  # both hits are the same expected passage
    assert score.mrr == pytest.approx(1 / 2)
    assert score.precision == pytest.approx(2 / 3)
    assert score.hit == 1.0


def test_the_cutoff_truncates_the_ranking():
    matches = [EMPTY, BOTH]

    assert score_ranking(matches, expected=2, k=1) == CutoffScore(k=1, recall=0.0, precision=0.0, mrr=0.0, hit=0.0)
    assert score_ranking(matches, expected=2, k=5) == CutoffScore(k=5, recall=1.0, precision=0.2, mrr=0.5, hit=1.0)


def test_an_empty_or_irrelevant_ranking_scores_zero():
    assert score_ranking([], expected=1, k=3) == CutoffScore(k=3, recall=0.0, precision=0.0, mrr=0.0, hit=0.0)
    assert score_ranking([EMPTY, EMPTY], expected=1, k=3).hit == 0.0
    with pytest.raises(ValueError):
        score_ranking([FIRST], expected=1, k=0)


def test_macro_average_weighs_every_question_equally():
    perfect = score_ranking([BOTH], expected=2, k=5)       # recall 1.0
    half = score_ranking([FIRST], expected=2, k=5)          # recall 0.5
    nothing = score_ranking([EMPTY], expected=4, k=5)       # recall 0.0

    average = macro_average([perfect, half, nothing])

    assert average.recall == pytest.approx(0.5)
    assert average.hit == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        macro_average([perfect, score_ranking([BOTH], expected=2, k=1)])


# --- golden set ------------------------------------------------------------

def test_expectations_match_on_case_and_whitespace_insensitive_text():
    found = chunk("c1", text="BERT  was\npre-trained   by Google").model_copy(
        update={"filename": "Bert.pdf", "page_number": 3, "doc_id": "d7"})

    assert Expectation(must_contain=["pre-trained by google"]).matches(found)
    assert Expectation(filename="bert.pdf", page=3, doc_id="d7").matches(found)
    assert not Expectation(filename="other.pdf").matches(found)
    assert not Expectation(page=4).matches(found)
    assert not Expectation(chunk_id="c2").matches(found)


def test_normalise_folds_what_pdf_extraction_does_to_text():
    """Measured on a real paper: ligatures, curly quotes, en-dashes and line-end hyphens are all in
    the stored text, and a golden phrase is typed in plain ASCII. Each of these was a silent miss."""
    found = chunk("c1", text="The \ufb01rst big challenge is the general IT infrastruc-\nture, "
                             "the \u201cDigital Twin\u201d \u2013 see pages 10\u201320.")

    assert Expectation(must_contain=["the first big challenge"]).matches(found)    # fi ligature
    assert Expectation(must_contain=["general IT infrastructure"]).matches(found)  # hyphen + line break
    assert Expectation(must_contain=['the "Digital Twin"']).matches(found)         # curly quotes
    assert Expectation(must_contain=["see pages 10-20"]).matches(found)            # en-dash
    assert not Expectation(must_contain=["the second big challenge"]).matches(found)


def test_every_phrase_of_one_expectation_has_to_be_in_the_same_chunk():
    found = chunk("c1", text="masked language model")

    assert Expectation(must_contain=["masked", "language model"]).matches(found)
    assert not Expectation(must_contain=["masked", "next sentence prediction"]).matches(found)


def test_a_question_reports_which_expectation_each_rank_satisfies():
    question = GoldenQuestion(id="q1", question="?", relevant=[
        {"must_contain": ["google"]}, {"must_contain": ["transformers"]}])  # type: ignore[list-item]

    matched = question.match_ranking([chunk("c1", text="nothing"), chunk("c2", text="Google uses transformers")])

    assert matched == [EMPTY, BOTH]


def test_a_golden_set_fails_loudly_on_nonsense():
    good = {"id": "q1", "question": "?", "relevant": [{"filename": "a.pdf"}]}
    with pytest.raises(ValidationError, match="chunk_id"):  # an expectation with no condition matches everything
        GoldenSet(questions=[{**good, "relevant": [{}]}])  # type: ignore[list-item]
    with pytest.raises(ValidationError, match="duplicate question ids: q1"):
        GoldenSet(questions=[good, {**good, "question": "??"}])  # type: ignore[list-item]
    with pytest.raises(ValidationError):  # a typo in a field name is not silently ignored
        GoldenSet(questions=[{**good, "relevant": [{"must_include": ["x"]}]}])  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        GoldenSet(questions=[{**good, "relevant": []}])  # type: ignore[list-item]


def test_the_shipped_example_set_stays_valid():
    example = GoldenSet.load(EXAMPLE_PATH)

    assert len(example.questions) >= 1
    assert all(q.relevant for q in example.questions)


def test_load_reports_the_question_a_broken_file_fails_on(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps({"questions": [{"id": "q1", "question": "?", "relevant": [{"page": "three"}]}]}))

    with pytest.raises(ValidationError, match="page"):
        GoldenSet.load(path)


# --- a scored run on fakes -------------------------------------------------

class QueryVectorIndex(FakeVectorIndex):
    """Hits per query, so a run over several golden questions is realistic."""

    def __init__(self, dense, keyword, by_id=None):
        super().__init__(by_id=by_id)
        self.dense, self.keyword = dense, keyword

    def search(self, query, top_k, doc_ids, tenant_id, min_score=0.5):
        self.search_calls.append((query, top_k, doc_ids, tenant_id, min_score))
        return [c.model_copy() for c in self.dense.get(query, [])]

    def keyword_search(self, query, top_k, doc_ids, tenant_id):
        self.keyword_calls.append((query, top_k, doc_ids, tenant_id))
        return [c.model_copy() for c in self.keyword.get(query, [])]

    def fetch_by_ids(self, chunk_ids):
        # Qdrant's retrieve promises no order, so hand them back front to back
        return list(reversed(super().fetch_by_ids(chunk_ids)))


class QueryGraphSearch(FakeGraphSearch):
    def __init__(self, hits):
        super().__init__()
        self.by_query = hits

    def search(self, query, top_k, doc_ids, tenant_id):
        self.calls.append((query, top_k, doc_ids, tenant_id))
        return self.by_query.get(query, [])


class BadReranker:
    """Deliberately drops the relevant chunks: a rerank row has to be the configured
    reranker's own ranking, not the fused one."""

    def rerank(self, chunks, query):
        return [c for c in chunks if "google" not in c.text.lower()]

    def warm(self) -> None:
        """On the port, so this fake does not drift from the adapters it stands in for."""


BERT = "who made bert"
TRANSFORMER = "what is a transformer"

GOLDEN = GoldenSet(name="fake set", questions=[  # type: ignore[list-item]
    {"id": "q1", "question": BERT, "relevant": [{"must_contain": ["google"]}]},
    {"id": "q2", "question": TRANSFORMER, "relevant": [{"must_contain": ["attention"]},
                                                       {"must_contain": ["encoder"]}]},
])


def build_stack():
    dense = {BERT: [chunk("c1", 0.9, "irrelevant"), chunk("c2", 0.8, "made by Google")],
             TRANSFORMER: [chunk("c5", 0.7, "self-attention layers")]}
    keyword = {BERT: [chunk("c2", 7.0, "made by Google")], TRANSFORMER: []}
    graph = {BERT: [("c3", 2.0), ("gone", 1.5), ("c4", 0.5)], TRANSFORMER: []}
    vector = QueryVectorIndex(dense, keyword, by_id={"c3": chunk("c3", 1.0, "Google again"),
                                                     "c4": chunk("c4", 0.4, "nothing relevant")})
    return vector, QueryGraphSearch(graph)


async def test_every_strategy_is_scored_on_its_own_ranking():
    vector, graph = build_stack()
    knobs = Knobs(cutoffs=(1, 3), rerank=False)

    evaluation = await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1", knobs=knobs)

    scores = {s.strategy: s for s in evaluation.strategies}
    assert list(scores) == ["vector", "keyword", "graph", "fused(k=60)"]
    # q1: dense ranks the irrelevant chunk first, keyword and graph rank a relevant one first
    assert scores["vector"].averages[1].recall == pytest.approx(0.25)  # q1 0.0, q2 0.5 of 2 passages
    assert scores["vector"].averages[3].recall == pytest.approx(0.75)  # q1 1.0, q2 still 0.5
    assert scores["keyword"].averages[1].recall == 0.5                 # q1 only: q2 has no keyword hits
    assert scores["graph"].averages[1].recall == 0.5
    # fusion puts the chunk two retrievers agreed on first, so q1's passage is already in the top 1
    assert scores["fused(k=60)"].averages[1].recall == pytest.approx(0.75)
    assert [q.question_id for q in scores["vector"].questions] == ["q1", "q2"]
    assert all(q.elapsed_ms >= 0 for s in evaluation.strategies for q in s.questions)


async def test_the_rrf_k_sweep_reuses_one_query_pass():
    vector, graph = build_stack()

    evaluation = await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1",
                                knobs=Knobs(cutoffs=(3,), rrf_ks=(10, 60), rerank=False))

    assert [s.strategy for s in evaluation.strategies] == ["vector", "keyword", "graph",
                                                           "fused(k=10)", "fused(k=60)"]
    # one dense, one BM25 and one graph call per question, however many fused rows there are
    assert len(vector.search_calls) == len(vector.keyword_calls) == len(graph.calls) == 2
    # every retriever is asked for the depth fusion sees, not the cutoff
    assert {call[1] for call in vector.search_calls} == {Knobs(cutoffs=(3,)).pool}


async def test_the_graph_row_keeps_the_graph_order_and_drops_chunks_qdrant_no_longer_has():
    vector, graph = build_stack()

    evaluation = await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1",
                                knobs=Knobs(cutoffs=(1, 5), rerank=False))

    graph_row = next(s for s in evaluation.strategies if s.strategy == "graph")
    q1 = next(q for q in graph_row.questions if q.question_id == "q1")
    assert q1.retrieved == 2  # ("gone", 1.5) is in the graph but no longer in Qdrant
    # the graph's own score decides the order, not whatever order the chunks come back in
    assert q1.scores[1].recall == 1.0 and q1.scores[5].recall == 1.0


async def test_a_graph_weight_sweep_adds_one_fused_row_per_weight():
    vector, graph = build_stack()

    evaluation = await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1",
                                knobs=Knobs(cutoffs=(3,), rrf_ks=(10, 60), graph_weights=(1.0, 0.2),
                                            rerank=False))

    # plain RRF keeps the short name; a weighted row says so
    assert [s.strategy for s in evaluation.strategies] == [
        "vector", "keyword", "graph",
        "fused(k=10)", "fused(k=10, graph=0.2)", "fused(k=60)", "fused(k=60, graph=0.2)"]
    assert len(vector.search_calls) == len(graph.calls) == 2  # still one query pass per question


async def test_a_graph_weight_of_zero_scores_the_same_as_leaving_the_graph_out():
    """The weight is the lever ADR-012 names, so 0 has to mean exactly 'without the graph'."""
    weighted = await evaluate(GOLDEN, *build_stack(), reranker=BadReranker(), tenant_id="t1",
                              knobs=Knobs(cutoffs=(1, 3), graph_weights=(0.0,), rerank=False))
    without = await evaluate(GOLDEN, *build_stack(), reranker=BadReranker(), tenant_id="t1",
                             knobs=Knobs(cutoffs=(1, 3), use_graph=False, rerank=False))

    weighted_row = next(s for s in weighted.strategies if s.strategy.startswith("fused"))
    plain_row = next(s for s in without.strategies if s.strategy.startswith("fused"))
    assert weighted_row.strategy == "fused(k=60, graph=0)"
    assert [q.scores for q in weighted_row.questions] == [q.scores for q in plain_row.questions]


async def test_the_graph_can_be_left_out_of_a_run():
    vector, graph = build_stack()

    evaluation = await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1",
                                knobs=Knobs(cutoffs=(3,), use_graph=False, rerank=False))

    assert [s.strategy for s in evaluation.strategies] == ["vector", "keyword", "fused(k=60)"]
    assert graph.calls == []


async def test_the_configured_reranker_gets_its_own_row():
    vector, graph = build_stack()

    evaluation = await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1",
                                knobs=Knobs(cutoffs=(1,), rerank=True))

    rows = {s.strategy: s.averages[1].recall for s in evaluation.strategies}
    assert "fused(k=60)+rerank" in rows
    # the fused row is fusion alone; only the rerank row pays for the configured reranker
    assert rows["fused(k=60)"] == pytest.approx(0.75) and rows["fused(k=60)+rerank"] == pytest.approx(0.25)


async def test_passages_no_strategy_found_are_reported():
    vector, graph = build_stack()

    evaluation = await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1",
                                knobs=Knobs(cutoffs=(3,), rerank=False))

    assert evaluation.unreachable() == {"q2": [1]}  # nothing retrieved mentions "encoder"
    misses = format_misses(evaluation)
    assert 'q2 · "encoder"' in misses
    assert "q1" not in misses


async def test_the_report_carries_every_strategy_in_both_shapes():
    vector, graph = build_stack()

    evaluation = await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1",
                                knobs=Knobs(cutoffs=(1, 3), rerank=False))

    table = format_table(evaluation)
    assert "recall@1" in table and "recall@3" in table and "mrr@3" in table
    assert all(name in table for name in ("vector", "keyword", "graph", "fused(k=60)"))
    assert "2 questions · tenant t1" in table
    assert "reranker BadReranker" in table  # a pass-through row must not read as a real rerank

    payload = json.loads(json.dumps(as_json(evaluation, "golden.json")))
    assert payload["golden_set"] == {"name": "fake set", "path": "golden.json", "questions": 2}
    assert payload["reranker"] == "BadReranker"
    assert payload["knobs"]["pool"] == 20 and payload["knobs"]["rrf_ks"] == [60]
    assert [s["strategy"] for s in payload["strategies"]][0] == "vector"
    assert payload["strategies"][0]["averages"]["3"]["recall"] == pytest.approx(0.75)
    assert payload["unreachable"] == {"q2": [1]}


# --- document reach: telling a missing document apart from a missed passage ---------------

def _doc_chunk(chunk_id: str, filename: str, text: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, doc_id=filename, text=text, filename=filename,
                          page_number=1, score=score, source="vector")


CROSS = GoldenSet(name="cross set", questions=[  # type: ignore[list-item]
    {"id": "reached-both", "question": BERT,
     "relevant": [{"filename": "a.pdf", "must_contain": ["present"]},
                  {"filename": "b.pdf", "must_contain": ["nowhere"]}]},
    {"id": "missing-one", "question": TRANSFORMER,
     "relevant": [{"filename": "a.pdf", "must_contain": ["present"]},
                  {"filename": "c.pdf", "must_contain": ["absent document"]}]},
])


async def test_document_reach_separates_a_missing_document_from_a_missed_passage():
    """connection@k is 0.0 for both of these questions and the reasons are different: one
    needs a document nothing retrieved, the other had both documents and missed a passage."""
    dense = {BERT: [_doc_chunk("a1", "a.pdf", "present words", 0.9),
                    _doc_chunk("b1", "b.pdf", "other words", 0.8)],
             TRANSFORMER: [_doc_chunk("a1", "a.pdf", "present words", 0.9)]}
    vector = QueryVectorIndex(dense, {BERT: [], TRANSFORMER: []})

    evaluation = await evaluate(CROSS, vector, QueryGraphSearch({}), BadReranker(),
                                tenant_id="t1", knobs=Knobs(cutoffs=(10,), rerank=False))

    conn = {s.strategy: s.questions for s in evaluation.strategies}
    for questions in conn.values():
        assert all(q.connection[10] == 0.0 for q in questions)

    reach = format_document_reach(evaluation)
    assert "missing-one · never retrieved 1 of 2: c.pdf" in reach
    assert "reached-both · all 2 documents retrieved" in reach


async def test_document_reach_is_empty_without_a_cross_document_question():
    """The old golden set is all single-document questions; the section must not appear."""
    vector, graph = build_stack()
    evaluation = await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1",
                                knobs=Knobs(cutoffs=(3,), rerank=False))
    assert format_document_reach(evaluation) == ""


# --- reach, as distinct from re-ranking what was already in the pool (ADR-021) ------------

class StubCitations:
    """The CitationRetriever's shape, with the expansion handed to it."""

    def __init__(self, by_query):
        self.by_query = by_query

    def expand(self, query, seed_chunks, top_k, tenant_id, doc_ids=None):
        return [c.model_copy(update={"source": "citation"}) for c in self.by_query.get(query, [])]


async def test_a_passage_the_pool_already_held_is_not_counted_as_reach():
    """The measure that made the citation weight look like it was working: lifting a chunk
    dense had at rank 40 scores recall, but it reached nothing new."""
    dense = {BERT: [chunk("c1", 0.9, "irrelevant"), chunk("c2", 0.8, "made by Google")],
             TRANSFORMER: []}
    vector = QueryVectorIndex(dense, {BERT: [], TRANSFORMER: []})
    citations = StubCitations({BERT: [chunk("c2", 0.8, "made by Google")]})

    evaluation = await evaluate(GOLDEN, vector, QueryGraphSearch({}), BadReranker(),
                                tenant_id="t1", knobs=Knobs(cutoffs=(10,), rerank=False),
                                citations=citations)

    rows = {s.strategy: s for s in evaluation.strategies}
    assert rows["fused(k=60)+cite"].averages[10].recall > 0     # it scores
    assert rows["fused(k=60)+cite"].beyond_pool_questions == 0  # and it reached nothing


async def test_a_passage_no_primitive_list_held_is_counted_as_reach():
    dense = {BERT: [chunk("c1", 0.9, "irrelevant")], TRANSFORMER: []}
    vector = QueryVectorIndex(dense, {BERT: [], TRANSFORMER: []})
    citations = StubCitations({BERT: [chunk("hop", 0.4, "made by Google")]})

    evaluation = await evaluate(GOLDEN, vector, QueryGraphSearch({}), BadReranker(),
                                tenant_id="t1", knobs=Knobs(cutoffs=(10,), rerank=False),
                                citations=citations)

    rows = {s.strategy: s for s in evaluation.strategies}
    assert rows["fused(k=60)+cite"].beyond_pool_questions == 1
    assert rows["citation"].beyond_pool_questions == 1
    assert rows["fused(k=60)"].beyond_pool_questions == 0  # the row without the hop


async def test_reach_is_judged_against_the_whole_primitive_list_not_the_cutoff():
    """A chunk dense held at rank 2 is in reach even when the cutoff is 1: the question is
    whether another list could have surfaced it, not whether it did."""
    dense = {BERT: [chunk("c1", 0.9, "irrelevant"), chunk("c2", 0.8, "made by Google")],
             TRANSFORMER: []}
    vector = QueryVectorIndex(dense, {BERT: [], TRANSFORMER: []})
    citations = StubCitations({BERT: [chunk("c2", 0.8, "made by Google")]})

    evaluation = await evaluate(GOLDEN, vector, QueryGraphSearch({}), BadReranker(),
                                tenant_id="t1", knobs=Knobs(cutoffs=(1,), rerank=False),
                                citations=citations)

    rows = {s.strategy: s for s in evaluation.strategies}
    assert rows["fused(k=60)+cite"].beyond_pool_questions == 0


async def test_the_reach_column_is_in_the_table():
    vector, graph = build_stack()
    evaluation = await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1",
                                knobs=Knobs(cutoffs=(3,), rerank=False))
    table = format_table(evaluation)
    header = next(line for line in table.splitlines() if line.startswith("strategy"))
    assert "reach" in header


async def test_the_pool_depth_can_be_overridden_and_is_what_the_retrievers_are_asked_for():
    """Depth decides what is reachable at all: of the 28 real expectations only 17 are in
    dense or BM25 within 40, and all 28 are within 320 (ADR-021). Without this knob the pool
    was pinned to `pool_size(max_k)` and had never been swept."""
    vector, graph = build_stack()
    knobs = Knobs(cutoffs=(10,), rerank=False, pool_depth=160)

    assert knobs.pool == 160
    await evaluate(GOLDEN, vector, graph, BadReranker(), tenant_id="t1", knobs=knobs)

    assert [call[1] for call in vector.search_calls] == [160, 160]
    assert [call[1] for call in vector.keyword_calls] == [160, 160]


async def test_without_the_override_the_pool_is_the_production_rule():
    knobs = Knobs(cutoffs=(10,))
    assert knobs.pool == 40
