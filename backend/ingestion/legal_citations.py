"""Legal citations: the cross-document edge the academic extractor cannot see (ADR-020).

`ingestion/citations.py` reads arXiv ids and DOIs, and a court opinion has neither. Measured
on the golden corpus, all 11 opinions carried **0** citation edges, which left 5 of the 13
cross-document questions permanently unreachable - the Chevron and Fourth Amendment chains
that half of ADR-015's corpus exists to test.

Two halves, and they fail for different reasons, so they are solved differently.

**What a document cites** comes from `eyecite`, not from a regex of ours. A reporter cite is
easy to match by hand; party names are not. Measured over the 44 documents, the surname
`jones` appears in 25 of them and 19 are not legal at all - author names fill reference
lists - with `miller` in 16 and `katz` in 12. A hand-rolled name matcher turns those into
false cross-cluster edges, which is the contamination the corpus is built to catch. What
makes a party name safe is that eyecite only reports one when it is anchored to a reporter
cite, so a stray "Jones" in a bibliography is never a citation and never reaches this module.

**What a document IS** cannot come from eyecite, because it is usually not in the text:
measured, only 3 of 11 opinions print their own reporter citation anywhere, and three of the
rest are slip opinions whose own citation is literally `603 U. S. ____`. But 11 of 11 print
their case name on page 1, so the identity is the **caption**, parsed here.

The key is therefore a party pair, `case:katz-v-united-states`, and never a single surname.
Known limit, measured rather than feared: two different cases DO share a caption here. There
is a *Jones v. United States*, 362 U. S. 257 (1960) as well as the 2012 one in this corpus,
and when us-v-jones-2012 was made identifiable the pair key promptly had Katz (1967) citing
it - 24 of 25 edges instead of 22, bought with 2 false ones. Qualifying the key with the
document's own reporter cite does not help, because the 3 opinions that print their own
citation print it without party names, so nothing attaches. The way in is the citation's
year, which eyecite already supplies; until then jones stays unidentified, because "a wrong
citation edge is worse than a missing one" is the rule everywhere else in this pipeline.
"""
from __future__ import annotations

import contextlib
import io
import re
import unicodedata
from dataclasses import dataclass

# Party words that identify nobody, so they never become part of a key.
_BOILERPLATE = {"inc", "co", "corp", "llc", "ltd", "et", "al", "the", "of", "a", "an",
                "appellant", "appellee", "petitioner", "respondent", "us", "usa"}

# Words a citing sentence puts in front of the plaintiff, which eyecite hands back as part of
# it: "Compare Smith v. Maryland" arrives with plaintiff "Compare Smith". Taking the first
# word then keys on `compare` - a missed edge when the citation is real, and a key on a
# sentence word rather than a name in every case. Stripped from the front only.
_SIGNALS = {"see", "compare", "accord", "cf", "eg", "ie", "also", "but", "quoting", "citing",
            "quoted", "cited", "overruled", "overruling", "affirmed", "reversed", "citation",
            "citations", "omitted", "in", "re", "and", "with", "e", "g", "i", "id", "ibid"}

# Lines that contain a case name which is never the document's own. Every modern slip
# opinion's syllabus notice cites "United States v. Detroit Timber & Lumber Co., 200 U. S.
# 321" on page 1, and the bound volumes' running header is "OCTOBER TERM, <year>" - so the
# first `X v. Y` in an opinion is one of those about as often as it is the caption.
_SKIP_LINE = re.compile(r"detroit timber|october term|notice:|reporter of decisions", re.IGNORECASE)

# The period is required. A caption writes "KATZ v. UNITED STATES"; what writes a bare " v "
# is PDF extraction of small caps - `Voorhees` comes out as `V oorhees`, the same artefact
# that renders raptor-2024's title as `R ECURSIVE A BSTRACTIVE`. Accepting a bare "v" gave
# five non-legal papers a case key apiece (`case:oorhees-v-open`, `case:erification-v-fact`),
# which produced no false edge only because nothing cited those keys - a latent one.
_SPLIT_V = re.compile(r"\s+v\.\s+")
# A caption can break across lines, and repairing that is DELIBERATELY not done. us-v-jones
# -2012 extracts as "UNITED STATES\nv\n. JONES"; joining those lines identifies it and wins
# the 2 edges into it - measured, 22 of 25 becomes 24 of 25 - and it also makes Katz (1967)
# cite Jones (2012), because Katz cites the OTHER *Jones v. United States*, 362 U. S. 257
# (1960). The chronology gate caught it. Two false edges for two true ones fails ADR-020's
# zero-false-positive rule, and "a wrong citation edge is worse than a missing one" is this
# pipeline's rule everywhere else, so jones stays unidentified until the key can tell the two
# Joneses apart - the citation's year, which eyecite already attaches, is the way in.
_CAPTION_LINES = 80          # the caption is in the first page, never deep in the opinion


def _fold(text: str) -> str:
    """Lowercase, drop punctuation, collapse space. `U. S. A.` and `U.S.A.` fold alike."""
    folded = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", folded)).strip()


def party_head(party: str) -> str:
    """A party's first identifying word; every spelling of the United States collapses to one.

    The head rather than the whole name because a citing document abbreviates what the
    caption spells out - `Natural Res. Def. Council` against `Natural Resources Defense
    Council, Inc.` - and the first word survives that.
    """
    words = _fold(party).split()
    while words and words[0] in _SIGNALS:
        words.pop(0)
    folded = " ".join(words)
    if folded.startswith("united states"):
        return "unitedstates"
    for word in words:
        if word not in _BOILERPLATE and len(word) > 2:
            return word
    return ""   # nothing identifying survived, so this side names no party


def case_key(plaintiff: str, defendant: str) -> str | None:
    """`case:katz-v-united-states` - a PAIR, so a bare surname can never be a key.

    Sorted, because a citation and a caption may disagree on which party comes first, and
    None when the two sides collapse to the same word, which means one of them was not a name.
    """
    heads = sorted({party_head(plaintiff), party_head(defendant)})
    if len(heads) != 2 or not all(heads):
        return None
    return "case:" + "-v-".join(heads)


@dataclass(frozen=True)
class LegalCitations:
    """What one opinion says it is, and the opinions it cites."""
    own: str | None
    cites: frozenset[str]


def find_own_case_key(text: str) -> str | None:
    """The opinion's own key, from the first caption line that is not boilerplate.

    Line-based on purpose. A lazy regex over the whole page loses the plaintiff: `chevron u.
    s. a. v. natural res. def. council` read as `s a v. natural` and produced a key for a
    case that does not exist. Taking the most frequent pair instead - on the theory that the
    running header repeats - was worse still, dropping 9 of 11.
    """
    for raw in (text or "").split("\n")[:_CAPTION_LINES]:
        if _SKIP_LINE.search(raw):
            continue
        # folded BEFORE the split test, but the period survives _fold only if kept, so the
        # raw line is what carries "v." - fold each side after splitting instead
        line = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", raw)).strip().lower()
        if not _SPLIT_V.search(f" {line} "):
            continue
        parts = _SPLIT_V.split(line, maxsplit=1)
        if len(parts) != 2:
            continue
        key = case_key(parts[0], parts[1])
        if key:
            return key
    return None


def find_cited_case_keys(text: str) -> set[str]:
    """Every case this text cites, by party pair, via eyecite's anchored citations.

    Only `FullCaseCitation` with both parties named counts. Short forms, `supra` and `id.`
    are left out: they refer back to a full citation in the same document, so the edge is
    already there, and resolving them adds no edge while adding a way to be wrong.
    """
    keys: set[str] = set()
    if not (text or "").strip():
        return keys
    for citation in _get_citations(text):
        if type(citation).__name__ != "FullCaseCitation":
            continue
        metadata = citation.metadata
        plaintiff = getattr(metadata, "plaintiff", None)
        defendant = getattr(metadata, "defendant", None)
        if not plaintiff or not defendant:
            continue
        key = case_key(plaintiff, defendant)
        if key:
            keys.add(key)
    return keys


def _get_citations(text: str):
    """eyecite, with its diagnostics kept out of our logs.

    It prints "Unknown overlap case" to stdout on some real inputs - harmless, and noise in
    a pipeline that logs one line per document.
    """
    from eyecite import get_citations
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return get_citations(text or "")


def scan_opinion(front_matter: str, body: str) -> LegalCitations:
    """The module's whole surface, shaped like `citations.scan_document`.

    The front matter gives the identity and the body gives the citations; the document never
    cites itself, so its own key is removed from what it cites.
    """
    own = find_own_case_key(front_matter)
    cites = find_cited_case_keys(body)
    return LegalCitations(own=own, cites=frozenset(cites - {own} if own else cites))
