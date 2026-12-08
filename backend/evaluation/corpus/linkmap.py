"""Verify each downloaded PDF is the document the manifest claims, then MEASURE the
citation links between them.

Why measured and not written down: a citation link asserted from memory is indistinguishable
from a wrong expectation, which is the trap ADR-012 names. Every edge in links_measured.json
is one document's text containing another document's identifier (an arXiv id, or a U.S.
Reports citation), found by exact match after the same normalisation the golden set uses.

    python -I linkmap.py
"""
import json
import re
import subprocess
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF_DIR, CACHE = HERE / "pdf", HERE / ".text_cache"
MANIFEST, OUT = HERE / "manifest.json", HERE / "links_measured.json"


def normalise(s: str) -> str:
    """NFKC + ligatures + quotes/dashes + de-hyphenate line breaks. Same traps as ADR-012."""
    s = unicodedata.normalize("NFKC", s)
    for a, b in (("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"'),
                 ("–", "-"), ("—", "-"), ("−", "-"), (" ", " ")):
        s = s.replace(a, b)
    s = re.sub(r"-\s*\n\s*", "", s)          # infrastruc-\nture -> infrastructure
    return re.sub(r"\s+", " ", s).strip()


def text_of(doc: dict) -> str:
    cache = CACHE / (doc["id"] + ".txt")
    if not cache.exists():
        CACHE.mkdir(exist_ok=True)
        r = subprocess.run(["pdftotext", str(PDF_DIR / doc["filename"]), "-"],
                           capture_output=True, text=True, timeout=300)
        cache.write_text(r.stdout)
    return cache.read_text()


def identifiers(doc: dict) -> list[tuple[str, str]]:
    """(kind, needle) pairs that only this document answers to. Needles are pre-normalised."""
    out = []
    if doc.get("arxiv_id"):
        out.append(("arxiv_id", doc["arxiv_id"]))
    if doc.get("citation"):
        m = re.match(r"(\d+)\s+U\.?\s?S\.?\s+(\d+)", doc["citation"])
        if m:                                  # "389 U. S. 347" and "389 U.S. 347" collapse alike
            out.append(("reporter_cite", f"{m.group(1)}U.S.{m.group(2)}"))
    if doc.get("citation"):                    # legal: the case name, for slip opinions with no
        out.append(("case_name", normalise(doc["title"]).lower()))   # bound citation yet
    elif doc.get("title") and len(doc["title"]) > 28:
        out.append(("title", normalise(doc["title"]).lower()[:60]))
    return out


TREATMENT = {
    "overrules": ("overrul",),
    "abrogates": ("abrogat",),
    "declines_to_extend": ("decline to extend", "declines to extend", "refuse to extend"),
    "distinguishes": ("distinguish",),
    "no_longer_controlling": ("no longer", "can no longer be regarded"),
    "repudiates": ("repudiat", "we reject"),
    "limits": ("we limit", "narrow", "do not extend"),
}


def treatment_evidence(body: str, needle: str, kind: str) -> list[dict]:
    """Windows around a citation that contain a treatment verb.

    This is a CANDIDATE, not a finding: the window proves the words are near the citation,
    not that the court did that to that case. The human confirms. Recording the span is the
    point - it makes a legal 'is this still good law' expectation reviewable in seconds.
    """
    needle = needle.lower()
    hay = re.sub(r"\s+", "", body).lower() if kind == "reporter_cite" else body.lower()
    found, seen = [], set()
    for m in list(re.finditer(re.escape(needle), hay))[:40]:
        lo, hi = max(0, m.start() - 260), m.end() + 260
        win = hay[lo:hi]
        verbs = sorted({label for label, keys in TREATMENT.items()
                        for k in keys if re.sub(r"\s+", "", k) in win})
        if verbs and tuple(verbs) not in seen:
            seen.add(tuple(verbs))
            found.append({"verbs": verbs, "span": win[:360]})
    return found[:3]


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    docs = [d for d in manifest["documents"] if (PDF_DIR / d["filename"]).exists()]
    texts, flat = {}, {}
    for d in docs:
        t = normalise(text_of(d))
        texts[d["id"]] = t.lower()
        flat[d["id"]] = re.sub(r"\s+", "", t)          # for reporter cites written "389 U. S. 347"

    # 1. is each file the document the manifest claims?
    title_check = []
    for d in docs:
        head = normalise(texts[d["id"]][:6000])
        probe = normalise(d["title"]).lower()
        squashed = re.sub(r"[^a-z0-9]", "", head)
        words = [w for w in re.findall(r"[a-z0-9]+", probe) if len(w) > 3]
        hits = sum(1 for w in words if w in head or w in squashed)
        ratio = hits / len(words) if words else 0.0
        title_check.append({"id": d["id"], "claimed_title": d["title"],
                            "distinctive_words_found": f"{hits}/{len(words)}",
                            "confirmed": ratio >= 0.6})

    # 2. measured citation edges
    edges, counts = [], {d["id"]: 0 for d in docs}
    for src in docs:
        body = texts[src["id"]]
        for tgt in docs:
            if src["id"] == tgt["id"]:
                continue
            for kind, needle in identifiers(tgt):
                found = needle in flat[src["id"]] if kind == "reporter_cite" else needle in body
                if found:
                    edge = {"from": src["id"], "to": tgt["id"], "type": "CITES",
                            "matched_on": kind, "needle": needle,
                            "cross_cluster": src["cluster"] != tgt["cluster"]}
                    if src.get("citation") and tgt.get("citation"):
                        ev = []
                        for k2, n2 in identifiers(tgt):
                            ev += treatment_evidence(texts[src["id"]], n2, k2)
                        if ev:
                            edge["candidate_treatment"] = ev
                            edge["treatment_reviewed"] = False
                    edges.append(edge)
                    counts[src["id"]] += 1
                    break

    by_id = {d["id"]: d for d in docs}
    indeg = {d["id"]: 0 for d in docs}
    for e in edges:
        indeg[e["to"]] += 1
    control_edges = [e for e in edges
                     if by_id[e["from"]]["cluster"].startswith("control")
                     or by_id[e["to"]]["cluster"].startswith("control")]
    isolated = [i for i in counts if counts[i] == 0 and indeg[i] == 0]

    OUT.write_text(json.dumps({
        "_note": "CITES edges measured from the PDFs' own text, not asserted. "
                 "matched_on says what proved it. Use these as ground truth for connection@k.",
        "title_verification": title_check,
        "unconfirmed_titles": [t["id"] for t in title_check if not t["confirmed"]],
        "edge_count": len(edges),
        "cross_cluster_edges": sum(1 for e in edges if e["cross_cluster"]),
        "control_contamination": control_edges,
        "isolated_documents": isolated,
        "out_degree": counts,
        "in_degree": indeg,
        "edges": sorted(edges, key=lambda e: (e["from"], e["to"])),
    }, indent=2) + "\n")

    print(f"titles confirmed {sum(t['confirmed'] for t in title_check)}/{len(title_check)}")
    bad = [t for t in title_check if not t["confirmed"]]
    for t in bad:
        print(f"  UNCONFIRMED {t['id']}: {t['distinctive_words_found']} - {t['claimed_title'][:70]}")
    print(f"\nmeasured CITES edges: {len(edges)} ({sum(1 for e in edges if e['cross_cluster'])} cross-cluster)")
    print(f"control contamination: {len(control_edges)} edge(s) touching a control document")
    for e in control_edges:
        print(f"  {e['from']} -> {e['to']} (matched on {e['matched_on']}: {e['needle'][:40]})")
    print(f"isolated documents (no edge in or out): {isolated or 'none'}")
    print("\nmost-cited inside the corpus:")
    for i, n in sorted(indeg.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {n:3}  {i}")


if __name__ == "__main__":
    main()
