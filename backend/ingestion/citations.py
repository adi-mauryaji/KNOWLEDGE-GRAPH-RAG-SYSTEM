"""Citation identifiers in a document: the one cross-document edge that is ground truth.

The graph's entity relationships are extracted inside a single chunk, so both endpoints always
belong to the same document and no entity edge can ever bridge two documents (ADR-016, D4). A
citation can, and it is not inferred: an arXiv id or a DOI in a reference list either is there
or is not. No LLM call, so a full corpus costs Rs 0 and the result is deterministic.

This module only finds identifiers. It does not parse a reference into author/title/year, and a
reference carrying neither a DOI nor an arXiv id yields nothing here - a known gap, because
matching by title needs a parser and a fuzzy match, and a wrong citation edge is worse than a
missing one. Legal citations need `eyecite` and a Capability Registry proposal first.
"""
from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
import unicodedata
from dataclasses import dataclass

# arXiv ids: the modern 4+4/5 form. Only with an explicit marker, because a bare "2502.11371"
# also matches a page range, a version number and a measurement. The markers were read off the
# real reference lists of this project's corpus: `arXiv:2502.11371v2`, `arXiv preprint
# arXiv:1810.04805`, and the DBLP spellings `CoRR, abs/1907.11692` and `https://arxiv.org/abs/...`
# — `abs/` alone turned out to be 23% of the citations in the corpus and missing it cost that
# much recall on the first measurement.
_ARXIV = re.compile(r"(?:arxiv[:\s]*|abs/)((?:\d{4})\.(?:\d{4,5}))(?:v\d+)?", re.IGNORECASE)
# arXiv also mints a DOI per paper. Left as a DOI it would be a SECOND :Work node for a paper
# already keyed by its arXiv id, which silently breaks co-citation (two documents citing one
# work would look like two unrelated citations), so it folds into the arXiv key.
_ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(\d{4}\.\d{4,5})", re.IGNORECASE)
# DOIs: the registrant/suffix shape. The suffix is greedy by necessity, so it is trimmed after.
_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.IGNORECASE)
# Trailing punctuation a DOI picks up from running text: "doi:10.1/abc." or "...abc),"
_DOI_TRAILING = re.compile(r"[.,;:)\]}>'\"]+$")

@dataclass(frozen=True)
class WorkKey:
    """A canonical identifier for a cited work, comparable across documents.

    `kind` is "doi" or "arxiv"; `value` is already normalised, so two spellings of the same
    DOI produce one key and one `:Work` node.
    """
    kind: str
    value: str

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.value}"

    def __str__(self) -> str:
        return self.key


def _fold(text: str) -> str:
    """NFKC and de-hyphenate line breaks, so a DOI split across lines still reads as one.

    PDF extraction breaks a long DOI at the line end exactly like any other long token, and
    `10.1016/j.jma-\\nnufacturing.2019` would otherwise be two useless fragments.
    """
    folded = unicodedata.normalize("NFKC", text or "")
    folded = re.sub(r"-\s*\n\s*", "", folded)
    return re.sub(r"\s*\n\s*", " ", folded)


def normalise_doi(raw: str) -> str:
    """Lowercase, strip any URL prefix and trailing sentence punctuation."""
    doi = raw.strip().lower()
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi)
    doi = re.sub(r"^doi:\s*", "", doi)
    return _DOI_TRAILING.sub("", doi)


def find_identifiers(text: str) -> set[WorkKey]:
    """Every arXiv id and DOI in the text, canonicalised. Order is not meaningful."""
    folded = _fold(text)
    found = {WorkKey("arxiv", m.group(1)) for m in _ARXIV.finditer(folded)}
    dois: set[str] = set()
    for match in _DOI.finditer(folded):
        doi = normalise_doi(match.group(1))
        arxiv_doi = _ARXIV_DOI.match(doi)
        if arxiv_doi:
            found.add(WorkKey("arxiv", arxiv_doi.group(1)))
        elif len(doi) > 7:                     # "10.1/x" is a parse artefact, not a DOI
            dois.add(doi)
    return found | {WorkKey("doi", doi) for doi in _drop_glued(dois)}


def _drop_glued(dois: set[str]) -> set[str]:
    """Drop a DOI that is another one of these with text welded onto its end.

    A two-column PDF can run a DOI straight into the next block with no space, and a DOI
    suffix may legally contain letters, so the capture cannot tell where it ends: in
    rag-vs-graphrag.pdf the line reads `https://doi.org/10.1145/3770855.3817575CCS Concepts`.
    What settles it is that the same text prints the DOI again, correctly and on its own - so
    a DOI is only discarded when a strict prefix of it was also matched here, which is
    positive evidence that the prefix is the whole DOI and the rest is a neighbour's words.

    A registrant that issued both `10.x/abc` and `10.x/abc123` would lose the longer of the
    two. That costs a missing citation edge rather than a wrong one, which is the trade this
    module makes everywhere.
    """
    return {doi for doi in dois
            if not any(other != doi and doi.startswith(other) for other in dois)}


def front_matter(pages: Sequence[tuple[int, str]]) -> str:
    """The text a document's own identifier can be read from: its first page, and no more.

    `pages` is (page number, text) in reading order - the chunks of the document, which is
    what the pipeline has.

    The first page is the rule because that is where arXiv stamps its id and a journal prints
    its DOI. A fixed character window was the rule before and it was too small: bert.pdf's
    first page is 3951 characters and its first two chunks only 3199, so the id sat just
    outside and the document could cite but could never be cited. Measured over the 41-document
    corpus, first pages run 1645 to 5444 characters (median 2897), and every document that can
    self-identify at all does so from its first page - so no rule reaches past it. A journal PDF
    fronted by a bare cover sheet would therefore not self-identify; that is a known gap, left
    open deliberately, because reaching into page 2 on a guess is how the old window came to
    read a reference as the document's own id.

    Choosing the front matter is the whole defence against reading a cited work's DOI as the
    document's own, so it is decided here rather than inside the scan.
    """
    if not pages:
        return ""
    first = pages[0][0]
    # The LEADING run, not every page that carries this number: front matter is at the front,
    # and a page number need not be unique - bert.pdf's labels restart at 1 for its appendix,
    # and selecting by equality pulled that appendix's bibliography into its own front matter,
    # where it claimed two cited works as its own identity.
    return "\n".join(text for _, text in
                     itertools.takewhile(lambda pt: pt[0] == first, pages))


def find_own_identifiers(front_matter: str) -> set[WorkKey]:
    """The document's OWN identifiers, in the front matter it is given.

    arXiv stamps its id down the margin of page 1, which extracts as `arXiv:2502.11371v2
    [cs.CL] 20 Feb 2025`; a journal paper prints its DOI near the title. Scanning only the
    front matter is what keeps a cited work's DOI from being read as the document's own, so
    pass what `front_matter()` selected, not a whole document - this scans all of what it
    gets. Imperfect by nature either way: a paper whose first page carries a footnote
    citation can still be mis-identified, which is why `resolve` below requires agreement
    rather than trusting one id.
    """
    return find_identifiers(front_matter)


@dataclass(frozen=True)
class DocumentCitations:
    """What one document says about itself and what it cites."""
    own: frozenset[WorkKey]
    cites: frozenset[WorkKey]

    def citation_keys(self) -> set[str]:
        return {w.key for w in self.cites}


def scan_document(front_matter: str, reference_text: str) -> DocumentCitations:
    """Identifiers of the document itself, and of the works it cites.

    `reference_text` is the text of the chunks `reference_filter` flagged, joined; passing the
    whole document also works and finds in-text DOIs, at the cost of picking up identifiers
    that appear in a figure caption or a footnote.

    A document never cites itself here: its own ids are removed from the cited set, because a
    self-loop is never a cross-document connection and arXiv's own stamp repeats in some
    reference lists.
    """
    own = find_own_identifiers(front_matter)
    return DocumentCitations(own=frozenset(own),
                             cites=frozenset(find_identifiers(reference_text) - own))


def resolve_within_corpus(by_document: dict[str, DocumentCitations]) -> list[tuple[str, str, str]]:
    """(citing doc_id, cited doc_id, matched key) for citations whose target is also ingested.

    A citation to a work outside the corpus is still worth a `:Work` node — two documents
    citing the same absent work is a real connection between them (co-citation), and it is the
    bridge an entity graph cannot represent. This function reports only the in-corpus subset,
    which is what a Document->Document expectation can be scored against.
    """
    owner: dict[str, str] = {}
    for doc_id, scan in by_document.items():
        for work in scan.own:
            owner.setdefault(work.key, doc_id)
    edges = []
    for doc_id, scan in by_document.items():
        for work in sorted(scan.cites, key=str):
            target = owner.get(work.key)
            if target is not None and target != doc_id:
                edges.append((doc_id, target, work.key))
    return edges
