from ingestion.reference_filter import (
    DEFAULT_MARKER_THRESHOLD,
    looks_like_reference_list,
    reference_marker_count,
)

# Real text from the ingested corpus (1910.01719v1.pdf), so the thresholds are tested
# against what the parser actually produces rather than invented strings.
REFERENCE_CHUNK = (
    "Rep., October 2018, accessed: 2019-08-05. [3] E. Escorsa. (2018) Digital twin: a glimpse "
    "at the main patented developments. Accessed: 2019-08-29. [Online]. Available: "
    "https://www.example.org/ [4] A. Author, \"A title,\" IEEE Trans. Ind. Informat., vol. 15, "
    "no. 4, pp. 2405-2415, 2019."
)
BODY_CHUNK_CITING_WORKS = (
    "keeping network structures and management simple [439]-[441]. Unmanned Aerial Systems "
    "(UAS) cooperations are also studied for data collection in remote areas."
)
CONCLUSION_CHUNK = (
    "Finally, we would like to highlight the importance of standardization. It can be argued "
    "that in a fully connected and interactive world, different physical assets must agree."
)


def test_flags_a_citation_entry():
    assert looks_like_reference_list(REFERENCE_CHUNK)


def test_keeps_body_prose_that_cites_many_works():
    # The reason markers are counted instead of bracketed numbers: this chunk carries
    # three bracketed references and is still the paper's own content.
    assert not looks_like_reference_list(BODY_CHUNK_CITING_WORKS)


def test_keeps_the_papers_conclusion():
    assert not looks_like_reference_list(CONCLUSION_CHUNK)


def test_empty_and_none_text_are_not_references():
    assert not looks_like_reference_list("")
    assert reference_marker_count(None) == 0  # type: ignore[arg-type]


def test_threshold_zero_disables_the_filter():
    assert not looks_like_reference_list(REFERENCE_CHUNK, threshold=0)
    assert not looks_like_reference_list(REFERENCE_CHUNK, threshold=-1)


def test_threshold_is_a_count_not_a_ratio():
    one_marker = "The system uses a model described in vol. 2 of the handbook."
    assert reference_marker_count(one_marker) == 1
    assert not looks_like_reference_list(one_marker)
    assert looks_like_reference_list(one_marker, threshold=1)


def test_default_threshold_is_three():
    assert DEFAULT_MARKER_THRESHOLD == 3
