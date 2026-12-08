"""Citation identifier extraction: the forms were read off the real corpus, so they are pinned.

Measured on the 41-document golden corpus: 69 of the 70 in-corpus citation edges that were
independently derived in `evaluation/corpus/links_measured.json`, with ZERO false positives.
The one miss is pinned below as intended behaviour, not as a bug - a wrong citation edge is
worse than a missing one, so a bare number is never read as an arXiv id.
"""
from ingestion.citations import (
    DocumentCitations,
    WorkKey,
    find_identifiers,
    front_matter,
    find_own_identifiers,
    normalise_doi,
    resolve_within_corpus,
    scan_document,
)


def keys(text: str) -> set[str]:
    return {w.key for w in find_identifiers(text)}


# --- arXiv spellings, all four seen in the corpus's own reference lists -------------------

def test_plain_arxiv_marker() -> None:
    assert keys("See arXiv:1810.04805 for details") == {"arxiv:1810.04805"}


def test_version_suffix_is_dropped_so_versions_are_one_work() -> None:
    assert keys("arXiv:2502.11371v2") == keys("arXiv:2502.11371") == {"arxiv:2502.11371"}


def test_arxiv_preprint_arxiv_double_marker() -> None:
    assert keys("arXiv preprint arXiv:1907.11692, 2019") == {"arxiv:1907.11692"}


def test_dblp_corr_abs_form() -> None:
    """`CoRR, abs/...` was 23% of the corpus's citations; missing it cost 22 points of recall."""
    assert keys("A robustly optimized BERT approach. CoRR, abs/1907.11692") == {"arxiv:1907.11692"}


def test_arxiv_org_url_form() -> None:
    assert keys("URL https://arxiv.org/abs/2404.16130.") == {"arxiv:2404.16130"}


def test_five_digit_arxiv_id() -> None:
    assert keys("arXiv:2612.08799") == {"arxiv:2612.08799"}


def test_a_bare_number_is_never_an_arxiv_id() -> None:
    """Deliberate: `pp. 1909.11942` and a version number look identical to an id.

    This is the single ground-truth edge the extractor misses on the real corpus
    (kaplan-scaling-2020 -> albert-2019, written `representations, 2019, 1909.11942.`).
    Accepting it would mean matching page ranges and measurements too.
    """
    assert keys("representations, 2019, 1909.11942. 9") == set()


# --- DOIs ---------------------------------------------------------------------------------

def test_doi_found_and_lowercased() -> None:
    assert keys("DOI: 10.1016/J.JMSY.2019.10.001") == {"doi:10.1016/j.jmsy.2019.10.001"}


def test_doi_url_prefix_stripped() -> None:
    assert keys("https://doi.org/10.1145/3394486") == {"doi:10.1145/3394486"}


def test_doi_trailing_sentence_punctuation_stripped() -> None:
    assert keys("(doi:10.1145/3394486).") == {"doi:10.1145/3394486"}


def test_two_spellings_of_one_doi_make_one_key() -> None:
    assert keys("10.1145/3394486 and https://dx.doi.org/10.1145/3394486,") == {"doi:10.1145/3394486"}


def test_doi_split_by_a_line_end_hyphen_is_rejoined() -> None:
    assert keys("10.1016/j.jma-\nnufacturing.2019.001") == {"doi:10.1016/j.jmanufacturing.2019.001"}


def test_arxiv_doi_folds_into_the_arxiv_key() -> None:
    """Otherwise one paper gets two :Work nodes and co-citation silently stops working."""
    assert keys("doi: 10.48550/ARXIV.2401.18059") == {"arxiv:2401.18059"}


def test_arxiv_doi_and_arxiv_id_in_one_reference_collapse() -> None:
    text = "CoRR, abs/2401.18059. doi: 10.48550/arXiv.2401.18059. URL https://arxiv.org/abs/2401.18059."
    assert keys(text) == {"arxiv:2401.18059"}


def test_a_fragment_too_short_to_be_a_doi_is_rejected() -> None:
    assert keys("10.1/x") == set()


def test_normalise_doi_is_idempotent() -> None:
    once = normalise_doi("https://doi.org/10.1145/3394486.")
    assert once == normalise_doi(once) == "10.1145/3394486"


# --- own identifiers ----------------------------------------------------------------------

def test_own_id_read_from_the_arxiv_margin_stamp() -> None:
    front = "Attention Is All You Need\narXiv:1706.03762v5 [cs.CL] 2 Aug 2023\nAbstract"
    assert find_own_identifiers(front) == {WorkKey("arxiv", "1706.03762")}


def test_the_scan_reads_all_of_the_front_matter_it_is_given() -> None:
    """Choosing the front matter is front_matter()'s job, not the scan's: the scan used to
    truncate at 4000 characters too, and that hidden second limit is what cut bert.pdf's id."""
    front = "Title\narXiv:1706.03762\n" + "body " * 2000 + "arXiv:9999.99999"
    assert find_own_identifiers(front) == {WorkKey("arxiv", "1706.03762"),
                                           WorkKey("arxiv", "9999.99999")}


def test_a_document_carrying_no_identifier_yields_none() -> None:
    """Real case: a submission-version PDF with no arXiv stamp anywhere in its text."""
    assert find_own_identifiers("Main Manuscript for\nA landscape-level pangenomic framework") == set()


# --- a DOI welded to its neighbour --------------------------------------------------------

def test_a_doi_run_into_the_next_column_is_dropped_for_the_clean_one() -> None:
    """Real line from rag-vs-graphrag.pdf, whose layout welds the DOI to a heading."""
    text = ("https://doi.org/10.1145/3770855.3817575CCS Concepts - Information systems ... "
            "ACM, New York, NY, USA, 12 pages. https://doi.org/10.1145/3770855.3817575")
    assert keys(text) == {"doi:10.1145/3770855.3817575"}


def test_a_welded_doi_with_no_clean_copy_is_kept_as_found() -> None:
    """Without the clean copy there is no evidence of where the DOI ends, and guessing could
    discard a real one, so it stays - a wrong edge is worse than this."""
    assert keys("https://doi.org/10.1145/3770855.3817575CCS Concepts") == \
        {"doi:10.1145/3770855.3817575ccs"}


def test_two_unrelated_dois_are_both_kept() -> None:
    assert keys("10.1145/3394486 and 10.1038/s41586-021-03819-2") == \
        {"doi:10.1145/3394486", "doi:10.1038/s41586-021-03819-2"}


# --- front matter selection ---------------------------------------------------------------

def test_front_matter_is_the_whole_first_page() -> None:
    """bert.pdf's first page is 3951 characters across 3 chunks and carries the arXiv stamp at
    its end; the first two chunks are 3199 and miss it. That is the bug this rule fixes."""
    pages = [(1, "a" * 1600), (1, "b" * 1600), (1, "c" * 750 + " arXiv:1810.04805"),
             (2, "page two")]  # bert's shape: three chunks on page 1, the stamp in the third
    selected = front_matter(pages)
    assert "arXiv:1810.04805" in selected
    assert "page two" not in selected


def test_front_matter_stops_at_the_bibliography() -> None:
    pages = [(1, "Title arXiv:1706.03762"), (2, "body " * 800), (9, "[1] arXiv:9999.99999")]
    assert find_own_identifiers(front_matter(pages)) == {WorkKey("arxiv", "1706.03762")}


def test_front_matter_is_the_leading_run_not_every_page_so_numbered() -> None:
    """bert.pdf's labels restart at 1 for its appendix, so page 1 occurs twice; the second
    one holds the tail of its bibliography."""
    pages = [(1, "Title arXiv:1706.03762"), (2, "body"), (1, "[1] arXiv:9999.99999")]
    assert find_own_identifiers(front_matter(pages)) == {WorkKey("arxiv", "1706.03762")}


def test_front_matter_never_reaches_page_two() -> None:
    """Measured over the corpus, every document that can self-identify does so from page 1, so
    nothing reaches further - a cover-sheet PDF not self-identifying is the accepted cost."""
    pages = [(1, "Cover sheet"), (2, "Journal of Things https://doi.org/10.1145/3394486")]
    assert find_own_identifiers(front_matter(pages)) == set()


def test_front_matter_of_nothing_is_nothing() -> None:
    assert front_matter([]) == ""


def test_a_single_page_document_is_all_front_matter() -> None:
    assert front_matter([(1, "arXiv:1706.03762")]) == "arXiv:1706.03762"


# --- scan_document ------------------------------------------------------------------------

def test_a_document_never_cites_itself() -> None:
    scan = scan_document(front_matter="arXiv:1706.03762v5 [cs.CL]",
                         reference_text="[1] Vaswani et al. arXiv:1706.03762. [2] arXiv:1810.04805.")
    assert scan.own == {WorkKey("arxiv", "1706.03762")}
    assert scan.citation_keys() == {"arxiv:1810.04805"}


def test_references_with_no_identifiers_yield_no_citations() -> None:
    scan = scan_document("Title", "[1] M. Grieves, Digital Twin: Manufacturing Excellence, 2014.")
    assert scan.cites == frozenset()


# --- resolving inside the corpus ----------------------------------------------------------

def corpus() -> dict[str, DocumentCitations]:
    return {
        "A": scan_document("arXiv:1000.00001", "cites arXiv:1000.00002 and arXiv:2000.00009"),
        "B": scan_document("arXiv:1000.00002", "cites arXiv:2000.00009"),
        "C": scan_document("Main Manuscript", "cites arXiv:1000.00001"),
    }


def test_in_corpus_citation_becomes_an_edge() -> None:
    assert ("A", "B", "arxiv:1000.00002") in resolve_within_corpus(corpus())


def test_a_citation_to_a_work_outside_the_corpus_is_not_a_document_edge() -> None:
    """2000.00009 is cited by both A and B but is not ingested: that is co-citation, not an edge."""
    edges = resolve_within_corpus(corpus())
    assert all("2000.00009" not in key for _, _, key in edges)


def test_a_document_with_no_own_id_can_still_cite() -> None:
    assert ("C", "A", "arxiv:1000.00001") in resolve_within_corpus(corpus())


def test_no_self_loops() -> None:
    assert all(src != dst for src, dst, _ in resolve_within_corpus(corpus()))


def test_edges_are_deterministic() -> None:
    assert resolve_within_corpus(corpus()) == resolve_within_corpus(corpus())
