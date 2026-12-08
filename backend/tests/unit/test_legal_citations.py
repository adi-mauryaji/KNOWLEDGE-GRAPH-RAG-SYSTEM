"""Legal citation extraction (ADR-020). The cases are the ones the real corpus produced.

Measured on the 44-document corpus: 22 of the 25 independently derived legal edges recovered,
with zero false positives, zero edges touching a control document and zero edges pointing
forward in time. Each test below pins one thing that had to be got right to reach that.
"""
import pytest

from ingestion.legal_citations import (
    case_key,
    find_cited_case_keys,
    find_own_case_key,
    party_head,
    scan_opinion,
)


class TestPartyHead:

    @pytest.mark.parametrize("party,expected", [
        ("United States", "unitedstates"),
        ("UNITED STATES", "unitedstates"),
        ("United States of America", "unitedstates"),
        # a citing document abbreviates what the caption spells out; the first word survives
        ("Natural Resources Defense Council, Inc.", "natural"),
        ("Natural Res. Def. Council", "natural"),
        ("Chevron U. S. A. Inc.", "chevron"),
        ("Loper Bright Enterprises", "loper"),
    ])
    def test_the_first_identifying_word_wins(self, party, expected):
        assert party_head(party) == expected

    def test_boilerplate_is_never_the_head(self):
        assert party_head("The Co. of Smith") == "smith"


class TestCaseKey:

    def test_a_key_is_a_sorted_pair_so_either_order_matches(self):
        assert case_key("Katz", "United States") == case_key("United States", "Katz")
        assert case_key("Katz", "United States") == "case:katz-v-unitedstates"

    def test_two_sides_that_collapse_to_one_word_are_not_a_key(self):
        """One of them was not a party name, so the pair identifies nothing."""
        assert case_key("United States", "United States of America") is None
        assert case_key("Inc.", "Co.") is None


class TestOwnCaseKey:
    """The identity half. Measured: only 3 of 11 opinions print their own reporter citation,
    so the caption is the only identifier available, and 11 of 11 carry it."""

    def test_the_caption_is_read_through_its_abbreviations(self):
        page1 = ("CHEVRON U. S. A. v. NATURAL RES. DEF. COUNCIL 837\n"
                 "Syllabus\nCHEVRON U. S. A. INC. v. NATURAL RESOURCES DEFENSE COUNCIL, INC.")
        assert find_own_case_key(page1) == "case:chevron-v-natural"

    def test_the_slip_opinion_notice_is_not_the_documents_own_name(self):
        """Every modern opinion's page 1 cites Detroit Timber in its syllabus notice, and
        taking the first `X v. Y` read 3 of 11 opinions as `case:decisions-v-detroit`."""
        page1 = ("NOTICE: This opinion is subject to formal revision. Readers are requested to\n"
                 "notify the Reporter of Decisions, Supreme Court of the United States, of any\n"
                 "typographical errors. See United States v. Detroit Timber & Lumber Co., 200\n"
                 "U. S. 321, 337.\nKISOR v. WILKIE\nSyllabus")
        assert find_own_case_key(page1) == "case:kisor-v-wilkie"

    def test_the_bound_volume_running_header_is_skipped(self):
        page1 = "OCTOBER TERM, 1978\nSyllabus\nSMITH v. MARYLAND\n442 U. S. 735"
        assert find_own_case_key(page1) == "case:maryland-v-smith"

    def test_a_bare_v_is_not_a_caption(self):
        """PDF extraction of small caps turns `Voorhees` into `V oorhees` - the same artefact
        that renders raptor-2024's title as `R ECURSIVE A BSTRACTIVE`. Accepting a bare "v"
        gave five non-legal papers a case key apiece."""
        assert find_own_case_key("Dense Passage Retrieval, V oorhees and Open Domain QA") is None
        assert find_own_case_key("comparing v and w in the ablation") is None

    def test_a_document_with_no_caption_has_no_key(self):
        assert find_own_case_key("Attention Is All You Need\nAbstract") is None
        assert find_own_case_key("") is None


class TestCitedCaseKeys:
    """The citing half, which is eyecite's. The property that matters is what it does NOT
    report: measured over the corpus, `jones` appears in 25 documents and 19 are not legal."""

    def test_a_citation_anchored_to_a_reporter_cite_is_read(self):
        text = "See Katz v. United States, 389 U. S. 347, 351 (1967)."
        assert find_cited_case_keys(text) == {"case:katz-v-unitedstates"}

    def test_a_surname_in_a_bibliography_is_not_a_citation(self):
        """The whole reason this module uses a library instead of a regex."""
        text = ("[14] Jones, M. and Miller, K. Scaling laws for neural language models. "
                "arXiv preprint arXiv:2001.08361. See also Katz et al., 2019.")
        assert find_cited_case_keys(text) == set()

    def test_several_citations_in_one_passage(self):
        text = ("Compare Smith v. Maryland, 442 U. S. 735 (1979), with United States v. "
                "Miller, 425 U. S. 435 (1976).")
        assert find_cited_case_keys(text) == {"case:maryland-v-smith",
                                             "case:miller-v-unitedstates"}

    def test_a_citation_with_no_party_names_yields_nothing(self):
        """A key is a pair; half a pair identifies nothing, so it is dropped rather than
        guessed at."""
        assert find_cited_case_keys("See 389 U. S. 347, 351.") == set()

    def test_empty_text(self):
        assert find_cited_case_keys("") == set()


class TestScanOpinion:

    def test_an_opinion_never_cites_itself(self):
        scan = scan_opinion(
            front_matter="KATZ v. UNITED STATES\nSyllabus",
            body="Katz v. United States, 389 U. S. 347 (1967); Olmstead v. United States, "
                 "277 U. S. 438 (1928).")
        assert scan.own == "case:katz-v-unitedstates"
        assert scan.cites == {"case:olmstead-v-unitedstates"}

    def test_a_document_that_cites_without_identifying_itself(self):
        """A paper citing a case is a real edge; it just cannot be cited back."""
        scan = scan_opinion(front_matter="Some Paper\nAbstract",
                            body="citing Katz v. United States, 389 U. S. 347 (1967)")
        assert scan.own is None
        assert scan.cites == {"case:katz-v-unitedstates"}
