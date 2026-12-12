# Retrieval evaluation harness

Phase 2 step 1. Scores dense, BM25, graph and fused retrieval on a golden set, so RRF k, the
reranker and every later retrieval change are judged on numbers instead of impressions.

Retrieval only: no LLM call, so a run costs ₹0. It needs Qdrant and Neo4j up with the corpus the
golden set refers to; Postgres and the job queue are not touched.

## Run

```bash
cd backend
python -m evaluation.run --list-corpus          # which documents are ingested (writes the golden set)
python -m evaluation.run                        # score evaluation/golden_set.json
python -m evaluation.run --rrf-k 10,30,60,120   # one fused row per RRF k, on one query pass
python -m evaluation.run --cutoffs 1,3,5,10 --per-question --json runs/2026-12-04.json
python -m evaluation.run --no-graph             # what the graph retriever is worth
```

Output:

```
strategy               recall@1  recall@3  recall@5   mrr@5   hit@5    p@5   ms/q
vector                     0.25      0.58      0.67    0.52    0.83   0.13     30.4
keyword                    0.33      0.50      0.58    0.46    0.75   0.12      4.1
graph                      0.08      0.25      0.33    0.17    0.42   0.07     41.7
fused(k=60)                0.33      0.67      0.83    0.61    0.92   0.18      0.3
```

Only the dense row is cut by `min_score`; BM25 and the graph are not, so a question can show
`retrieved 0` for `vector` and hits for `keyword`. A `+rerank` row equal to its fused row means the
configured reranker changed nothing — the header names the class, so a pass-through is visible.

`recall@k` is passage-level: of the passages a question expects, how many are in the top k.
`mrr@k` is 1/rank of the first relevant chunk, `hit@k` the share of questions with any relevant
chunk, `p@k` relevant chunks ÷ k — with overlapping chunks two adjacent ones can satisfy the same
expectation, which lifts precision but not recall. Every question weighs the same (macro average).
`ms/q` times each retriever on its own — the API runs the three concurrently — and a fused row
times fusion, hydration and reranking only.

Below the table, passages that **no** strategy found are listed: usually a stale golden set or a
document that was never ingested, not a retrieval regression.

## Which extractor built the graph (`extractor_compare`)

The `graph` row above is only as good as the entities behind it, and there are two ways to get
them (ADR-042). This gate compares them on the same chunks:

```bash
python -m evaluation.extractor_compare --n 25                    # GLiNER vs Gemini, 25 Gemini calls
python -m evaluation.extractor_compare --n 25 --provider gliner \
    --replay evaluation/extractor_compare_2026-12-12_t0.5_plain.json --threshold 0.35
```

The thresholds are in the file, fixed before the run. `--replay` reads the LLM arm's entities out
of an earlier run's JSON, so a knob sweep on the local model costs no quota and compares against a
fixed reference. Three agreement numbers are reported: `strict` (the graph's own key), `loose`
(`graph_diagnostics.loose_key`) and `aligned` — the last one ignores name order and `et al`, and is
a diagnostic for how much of a disagreement is really a spelling difference, not a gate.

## Writing the golden set

`evaluation/golden_set.json`, checked in next to the code. `golden_set.example.json` shows every
form; `--list-corpus` gives the filenames and doc_ids.

A question lists the passages that answer it. A passage is named by what it contains, not by chunk
id, because chunk ids are new on every re-ingestion:

```json
{"id": "q1", "question": "What does BERT stand for?",
 "relevant": [{"filename": "bert.pdf", "must_contain": ["Bidirectional Encoder Representations"]}]}
```

A retrieved chunk matches an expectation when every field given matches: `must_contain` (all
phrases, case and whitespace insensitive), `filename`, `page`, `doc_id`, `chunk_id`. An expectation
with only a `filename` means any chunk of that document counts. `doc_ids` on the question scopes
the retrievers the way the chat request's document filter does. `chunk_id` is the Qdrant point id,
not a payload field.

Copy phrases in plain ASCII and do not worry about how the PDF stored them: matching folds
ligatures (`ﬁ`, `ﬂ`), curly quotes, en-dashes and words split by a line-end hyphen
(`infrastruc-`/`ture`), on both sides. Two things still bite: a genuinely hyphenated word split
across lines (`state-`/`of-the-art`), and boilerplate — a licence header repeated in many chunks
makes a useless expectation. Keep a phrase 4–10 words long and specific to one passage.

Keep it small and real: 10–30 questions a human has checked beats a large generated set. Add a
question whenever a bad answer is found — that is how the set grows.

## Shape

| File | Role |
|---|---|
| `metrics.py` | recall@k, MRR, precision@k, hit rate, macro average — plain Python, no retriever knowledge |
| `golden_set.py` | the golden set and its expectations (pydantic, `extra="forbid"` so a typo fails loudly) |
| `strategies.py` | one ranked list per strategy; `Knobs` is what a run measures |
| `harness.py` | `evaluate()`: every strategy × every question → `Evaluation` |
| `report.py` | the table, the misses, the JSON |
| `run.py` | the CLI; builds the query side through `bootstrap.build_retrieval_stack` |

The three retrievers run once per question, and each `fused(k=…)` row re-fuses those lists through
the production `HybridRetriever.fuse`, so a sweep is one query pass and no fusion logic is copied
here. `tests/unit/test_evaluation.py` covers the metrics, the matching and the strategies with
fakes, so none of it needs a running service.
