"""`source="citation"` is a real value the pipeline produces, and the models rejected it.

Found while syncing the ARCHITECTURE code map, not by a failing test: `RetrievedChunk.source`
and `Citation.source_type` were `Literal["vector","keyword","graph","hybrid"]`, while ADR-018's
citation retriever has set `source="citation"` since it shipped. It got away with it because
`model_copy(update=...)` does not validate - but `CitationService` CONSTRUCTS a `Citation`,
which does, so `POST /chat` raised a ValidationError the moment an answer cited a chunk that
only the citation expansion had found. `CITATION_EXPANSION` is on by default.
"""
from __future__ import annotations

from models.citation import Citation
from models.document import RetrievedChunk
from services.citation_service import CitationService

def citation_only() -> RetrievedChunk:
    """A factory, not a module constant: a constant would raise at import and the failure
    would be a collection error, which says nothing about which behaviour is missing."""
    return RetrievedChunk(chunk_id="c1", doc_id="d1", text="the passage", filename="f.pdf",
                          page_number=3, score=0.4, source="citation")


def test_a_chunk_the_citation_expansion_alone_found_is_a_valid_chunk():
    """HybridRetriever.fuse keeps the single source it was found by, so this is what reaches
    the citation service - it is not a copy-update trick but the pipeline's normal output."""
    assert citation_only().source == "citation"


def test_a_citation_carries_that_source_through_to_the_api_response():
    """`Citation` is constructed, not copy-updated, so pydantic validates here. This is the
    line that raised, and `/chat` declares `response_model=ChatResponse`."""
    assert Citation(citation_number=1, chunk_id="c1", doc_id="d1", filename="f.pdf",
                    page_number=3, text_snippet="the passage", score=0.4,
                    source_type="citation").source_type == "citation"


def test_the_citation_service_turns_a_citation_only_chunk_into_a_citation():
    """The end-to-end path of the bug: an answer whose marker names a citation-expansion chunk."""
    citations = CitationService().extract_citations("The answer is X [1].", [citation_only()])

    assert len(citations) == 1
    assert citations[0].source_type == "citation"


def test_a_retrieved_chunk_survives_a_json_round_trip_whatever_found_it():
    """A recorded run re-read from JSON must validate; it could not before, so any replay or
    cached response of a citation-sourced chunk would have failed at the boundary."""
    assert RetrievedChunk.model_validate(citation_only().model_dump()).source == "citation"


def test_every_source_label_the_fusion_can_produce_is_one_the_models_admit():
    """The guard that would have caught this when ADR-018 shipped, and will catch the next one.

    `HybridRetriever.fuse` labels its input lists and then writes the winning label onto the
    chunk with `model_copy(update=...)`, which does NOT validate - so the only thing standing
    between a new retriever and a 500 at the API boundary is this equality. Both models are
    checked, because `Citation.source_type` is where the constructor actually raised.
    """
    from typing import get_args

    from evaluation.strategies import GRAPH, KEYWORD, VECTOR
    from retrieval.citation_retriever import CITATION

    produced = {VECTOR, KEYWORD, GRAPH, CITATION, "hybrid"}  # "hybrid" = found by two or more

    assert produced == set(get_args(RetrievedChunk.model_fields["source"].annotation))
    assert produced == set(get_args(Citation.model_fields["source_type"].annotation))
