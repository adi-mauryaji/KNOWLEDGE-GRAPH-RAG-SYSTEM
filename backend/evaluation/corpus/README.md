# Golden corpus v1 — built to test cross-document connection finding

41 documents, 1391 pages, 3.9 M characters of extractable text. Not in git (`*.pdf` is
gitignored); `manifest.json` + `fetch.py` reproduce it byte-for-byte.

This corpus exists because the project's retrieval numbers were measured on 3 documents about
one topic, where the literature says a graph cannot pay off, and against 30 questions none of
which need a graph. It is **not** a demo corpus — the human uploads documents for the use-case
demo separately.

```bash
python fetch.py            # core tier only, 20 documents
python fetch.py --all      # all 41
python fetch.py --verify   # re-verify what is on disk
python -I linkmap.py       # verify identities, re-measure the citation edges
```

## What each cluster is for

| Cluster | Docs | Pages | What it makes testable |
|---|---|---|---|
| `llm-lineage` | 12 | 339 | Dense mutual citations + two documented disagreements (scaling laws; next-sentence prediction). Has a hub (`attention-2017`) and a periphery, so hub-domination is measurable. |
| `rag-graphrag` | 14 | 303 | The project's own domain, so the human can judge answers directly. Contains a live three-way research disagreement about whether GraphRAG works. |
| `scotus-4a` | 8 | 332 | Fourth Amendment chain 1928→2018. One real overruling, one real limiting, and one doctrinal reversal mid-chain. |
| `scotus-admin` | 3 | 224 | Chevron → Kisor → Loper Bright. An explicit overruling 40 years apart, which no dense retriever finds by similarity. |
| `control` | 3 | 171 | Unrelated field, zero citation overlap. A connection reported here is a false positive. |
| `control-adversarial` | 1 | 22 | Phylogenetic networks: full of "graph", "node", "edge", unrelated to graph retrieval. Catches a system that matches vocabulary instead of meaning. |

`tier: core` marks 20 documents (748 pages) that still contain every connection type, for when
the full corpus is too expensive to ingest.

## Ground truth: measured, not asserted

`links_measured.json` holds **136 `CITES` edges derived from the PDFs' own text** — one
document containing another's arXiv id or U.S. Reports citation, matched after the same
normalisation the golden set uses (NFKC, ligatures, quotes, de-hyphenated line breaks).
`matched_on` records what proved each edge. Nothing here was written from memory, which is the
trap ADR-012 names: an asserted link and a wrong expectation look identical from the outside.

Properties worth knowing, all measured:

- **25 cross-cluster edges** — real bridges between the two paper clusters.
- **0 edges touch a control document**, and the only four isolated documents are exactly the
  four controls. The negative controls are clean by measurement, not by assumption.
- **No edge points forward in time** in either legal chain, which is a correctness check on the
  matcher that passed.
- In-degree leaders: `bert-2018` 14, `t5-2019` 12, `roberta-2019` 9, `rag-2020` 9. The corpus
  reproduces the hub structure the project already struggles with, on purpose.

### Two things in here carry no authority yet

1. **`candidate_treatment` in `links_measured.json` is triage, not ground truth.** Keyword
   proximity to a citation finds the two real overrulings (`katz-1967 → olmstead-1928`,
   `loper-bright-2024 → chevron-1984`) but 7 candidates contain roughly 5 false positives —
   the verb sits near the citation without describing it. Use it to shortlist for review, never
   as an expectation. `treatment_reviewed: false` on every one.
2. **`curated_conflicts` in `manifest.json` is Claude-written and unreviewed.** Semantic
   disagreement cannot be derived by text matching, so those six items are the human's to
   confirm or reject before any question is scored against them (ADR-012).

## Known traps this corpus will spring

- **Small caps break phrase matching.** `raptor-2024`'s PDF renders its title as
  `R ECURSIVE A BSTRACTIVE`, so a plain phrase expectation misses it. Same family as the
  ligature and curly-quote traps already fixed in `normalise`, and not yet handled.
- **The reference filter will not fire on court opinions.** `EXTRACTION_REFERENCE_MARKERS`
  counts "vol.", "pp.", "doi:" — none of which appear in legal citations. The eight
  `scotus-4a` and three `scotus-admin` documents will be extracted in full, including their
  citation-dense passages. For legal documents that is probably correct (the citations *are*
  the connections) but it is untested and it makes the two halves of the corpus behave
  differently.
- **`loper-bright-2024` is 114 pages → 225 chunks**, more than two thirds of the entire old
  corpus in one document. Chunk-count skew is deliberate.
- **Scanned opinions carry OCR text**, clean but with artefacts (`unreason­ able` with a soft
  hyphen). Real-world input, and a fair test.

## Ingestion cost, measured

Chunking measured with the project's own loader and chunker (512/50, recursive): **2.23
chunks per page** across five representative documents (1.82 for an OCR'd opinion, 4.83 for a
dense two-column paper).

| | Pages | Est. chunks | Extraction calls/day at free-tier cap | Wall clock |
|---|---|---|---|---|
| core (20 docs) | 748 | ~1 670 | 500 | **~3.3 days** |
| full (41 docs) | 1391 | ~3 100 | 500 | **~6.2 days** |

Minus reference-list chunks the filter skips on the papers, so the true figure is lower for
`llm-lineage` and `rag-graphrag` and unchanged for the legal clusters.

**This is the finding that matters most about this corpus:** it cannot be ingested on the
Gemini free tier in under three days. Local extraction (GLiNER / GLiNER-Relex on CPU) stops
being an optimisation and becomes a precondition for using this dataset at all.

## Licensing

US court opinions are US government works, public domain. arXiv PDFs are the authors'
preprints, fetched for local evaluation only and not redistributed — hence manifest-not-bytes
in git. Nothing here should be republished.
