# Knowledge Graph RAG System — what it is, and what the measurements say

A retrieval-augmented question answering system over PDF documents, built as a modular
monolith with ports and adapters. It runs end to end on a laptop CPU at zero running cost.

This document is the short technical tour: the architecture, the numbers, and — the part
most of the engineering went into — **what was measured and did not work**. Setup and
operation are in [`../README.md`](../README.md).

Figures are from the live 44-document corpus at commit `8d1bbd4` (2026-12-13). Every one of
them re-reads for free from `backend/evaluation/`; the file is named beside each table.

---

## 1. In three sentences

Upload PDFs; they are parsed, chunked, embedded into Qdrant and read for entities into
Neo4j. A question runs four retrievers, fuses their ranked lists, reranks with a
cross-encoder, and asks an LLM to answer using only the retrieved passages, with a citation
marker per claim. Every retrieval and answer number in this document comes from a harness
that scores the production code path against two hand-built golden sets.

```
docker compose up -d --build      # five services; UI on :8501, API docs on :8000/docs
```

## 2. What is actually running

| | |
|---|---|
| Documents | **44** (41 in a designed corpus + 3 Digital Twin papers) |
| Chunks | **4 024** at `CHUNK_SIZE=390`, embedded with BGE locally (384-dim) |
| Graph | **3 860** `:Chunk`, **17 639** `:Entity`, **45 241** `:MENTIONS` |
| Citation graph | **1 596** `:CITES` over **1 221** `:Work`, of which 31 resolve → **91** document→document hops |
| Ports | **18**, each under a contract test |
| Tests | **580**, 0 skipped, **44** of them against live Postgres, Qdrant and Neo4j |
| Type check | pyright as a ratchet, pinned version, 29 errors and no new ones admitted |
| Decisions recorded | **46** ADRs, each with the measurement that settled it |
| Running cost | **₹0** — Gemini free tier for generation, everything else local |

## 3. Architecture

A modular monolith. The application core depends only on **18 Protocol classes** in
`backend/core/ports.py`; every database, model and provider sits behind one of them, and
`backend/bootstrap.py` is the single place that chooses the implementations.

```
    API (FastAPI)            Worker (Procrastinate, in-process by default)
         │                              │
         ▼                              ▼
    services/  ChatService · IngestionService · CitationService
         │
         ▼
    core/ports.py — 18 Protocols, every method takes tenant_id
         │
   ┌─────┴──────┬─────────────┬──────────────┬────────────┬──────────┐
   ▼            ▼             ▼              ▼            ▼          ▼
 Postgres    Qdrant        Neo4j        LLM gateway   Embedder   Reranker
 documents   dense +       chunks,      Gemini /      BGE /      cross-
 chunks      BM25 on       entities,    OpenAI        OpenAI /   encoder
 stages      one index     citations                  Gemini
 api_keys
 usage
```

Why it is worth the indirection, concretely: the evaluation harness builds the **query side
alone** from the same composition root (`build_retrieval_stack`) — no Postgres, no queue, no
LLM — so every measured number comes from the code that serves requests, and fusion is never
reimplemented in a test. Swapping the entity extractor from an LLM API to a local CPU model
(§6.1) changed one setting and no service code.

Two structural tests exist because nothing else would catch their failures:

- a port with **no adapter** fails the suite — `Retriever`, `Telemetry` and `Span` had gone a
  day with none;
- **every `/api/v1` route must depend on `get_tenant_id`** — a route that forgets it works
  perfectly and silently reads another tenant's rows.

## 4. The two paths

**Ingest** — `POST /upload` hashes the bytes, rejects a duplicate with **409** and the
existing document's `Location`, writes the document row plus four pending stage rows, stores
the blob and queues a job. The worker runs *parse → chunk → embed → extract*, recording each
stage's status in Postgres, so a crash resumes from the first unfinished stage (verified with
a `SIGKILL` mid-extract). Citations are recorded outside the four stages.

**Query** — `POST /chat`, or `POST /chat/stream` which sends the retrieved sources as a
Server-Sent Event **before the first token**:

```
tenant from the API key
   → dense (Qdrant) ∥ BM25 (Qdrant full-text) ∥ entity match (Neo4j)   concurrent, 40 each
   → citation expansion seeded on the best 3 dense documents
   → weighted reciprocal rank fusion (k=60; graph 0.1, citation 0.25)
   → cross-encoder rerank of the top 40
   → top_k chunks → context under a 4 000-token budget
   → LLM → citation markers resolved and verified
```

`top_k` defaults to **5** on the API (1–20 accepted). Retrieval figures below are reported at
cutoffs up to 10, which describes how deep the ranked list is right rather than how many
chunks one default request shows; the answer-quality runs used ten slots.

Where a question's 3.4–3.8 s goes, measured in the container:

| stage | time | share |
|---|---|---|
| cross-encoder rerank | 1.9–2.1 s | **55–56%** |
| LLM generation | 1.4–1.6 s | ~40% |
| dense search | 42–84 ms | ~2% |
| graph search | 9.6 ms | <1% |
| BM25 | 7–10 ms | <1% |
| citation hop | 4–12 ms | <1% |

The reranker is the largest stage, larger than the LLM. It is loaded at startup, because the
first question used to pay 2.9 s for the model load — 26.5 s on a container with a cold model
cache, where an 88 MB download landed inside a user's question.

## 5. What was measured

Two golden sets. Expectations are matched by **content**, not by chunk id, because chunk ids
change on every re-ingestion; the matcher folds PDF typography (ligatures, curly quotes,
line-end hyphens) on both sides.

- **30 questions** over 3 Digital Twin papers — ordinary single-document retrieval.
- **14 questions** over the 44-document corpus — 13 that require **two or more documents**,
  plus one control that must find nothing. This set exists to falsify the graph.

The corpus is designed, not scraped: six clusters, each making one connection type scorable —
a dense mutual-citation cluster of LLM papers; three RAG/GraphRAG papers that disagree with
each other; a Fourth Amendment chain containing a real overruling (Katz/Olmstead) and a real
limiting (Carpenter vs Smith+Miller); an administrative-law chain where Loper Bright overrules
Chevron 40 years later; and **two control clusters whose documents must produce no connection
at all**, so a false positive is detectable.

### Retrieval, shipped configuration

`backend/evaluation/eval_2026-12-13_idf_old30.json` · `..._idf_corpus.json`

| retriever | 30-q recall@1 | 30-q recall@10 | cross-doc recall@10 | cross-doc hit@10 |
|---|---|---|---|---|
| dense (BGE) | 0.617 | 0.850 | 0.071 | 0.143 |
| BM25 | 0.633 | 0.883 | 0.238 | 0.500 |
| graph (entities) | 0.217 | 0.500 | 0.107 | 0.214 |
| citation hop | 0.000 | 0.000 | 0.167 | 0.357 |
| fused | 0.667 | 0.883 | 0.167 | 0.357 |
| fused + citations | 0.667 | 0.883 | 0.202 | 0.357 |
| **+ cross-encoder (ships)** | **0.817** | **0.883** | **0.345** | **0.643** |

The cross-document column is the honest one. Each of those questions needs evidence from two
or more documents in the top ten, and the system gets **recall@10 0.345 / hit@10 0.643** —
usable, not solved. The single-document set is comfortable at **recall@1 0.817**.

### Answer quality

`backend/evaluation/answer_2026-12-10_old30.json` · `..._corpus.json`, judged by an LLM.
Retrieval for the shipped row is unchanged since, so these were not re-spent.

| | 30-q | cross-doc |
|---|---|---|
| expected passage reached the context | **30 of 30** | 10 of 29 |
| answer cited the expected passage | **30** (88% of expectations) | 7 (**24%**) |
| …of those it was shown | **100%** | 70% |
| every marker it used was supported | 29 of 30 | **14 of 14** |
| invented a marker | 3 | **0** |
| faithfulness (judged) | 1.00 | 1.00 |
| answer relevancy (judged) | 0.96 | 1.00 |
| control question refused | 1 of 1 | 1 of 1 |

Read together: when the right passage is in front of the model it cites it, and it does not
fabricate citations. The cross-document weakness is **upstream of the model** — only 10 of 29
expected passages reach the context at all.

## 6. What did not work — and how that is known

This is the part worth asking about. Eight levers were built or tuned, measured, and
**rejected on the evidence**; each is an ADR with its numbers.

### 6.1 The knowledge graph does not change the answer

The project is named after it, so this matters. Measured four independent times:

- Entity extraction was the only pipeline stage needing an API, and the free tier priced this
  corpus at **six days**. So it was replaced with **GLiNER**, a zero-shot span model running
  on the laptop CPU: a gate was fixed in a file *before* the run (recover ≥60% of the LLM's
  entities, ≥95% of chunks yield something, ≤2 s a chunk, deterministic) and it passed **5/5**
  — 96% coverage, 64% of the LLM's entities, 1.17 s a chunk. The whole corpus was then
  extracted in **55.9 minutes for ₹0**, and the graph went from empty to 17 639 entities.
- With the graph finally populated, the `graph` retriever row went from `0.000` to recall@10
  `0.500`, and **the shipped answer did not move one digit on either golden set.**
- Fixing the graph's scoring again (§6.2) improved the graph row again and **again left the
  shipped row where it was.**
- The cause is consistent across all of it: the cross-encoder was already recovering whatever
  the graph supplies. **The loss is point-wise passage selection, not candidate supply** — the
  reranker scores each passage alone, so it cannot prefer one of two passages in one document.

Also honest: with the local extractor there are **no entity-to-entity edges at all** (GliNER
has no relation head), so graph *traversal* contributes nothing and only the citation graph
bridges documents. A separate diagnostic confirmed that even with the LLM extractor, **0 of
692 entity relationships joined two documents** — a relationship is extracted inside one
chunk, so both its endpoints already share a document by construction. That is why the
citation graph was built.

### 6.2 The graph was ranking by upload order

The graph scored a chunk by the full-text score of the matched entity's **name**, which cannot
see how much of the corpus that entity covers. For one real question:

```
score 5.6028  df 111  digital twin          ← mentioned in 111 chunks
score 5.6028  df   1  Digital-Twin          ← mentioned in 1
score 4.6539  df 1-2  (eight more variants, all the same score)
```

68% of entities sit in exactly one chunk, so most chunks scored from a single entity, and the
tie-break was `chunk_id` — a UUIDv7, which is creation time, which is **the order the PDFs
happened to be uploaded in**. 91% of the returned candidate pool shared its score; the largest
tie group was 37 of 40.

Scoring is now `sum(weight · log(1 + N/df))` — textbook IDF, with `N` counted in the same
query so a new document is reflected at once. Eleven formulas were compared offline and nine
rejected: using the number of matched entities as a tie-break buys **literally nothing**, and
the only variant that genuinely broke the ties lost recall on both sets.

**The gate for this change failed**, and that is the finding: ties fell only from 0.91 to
0.86, because the entities *inside* a tie group share their document frequency too, and a
`:MENTIONS` edge carries no in-chunk frequency or position — so no per-chunk signal is left to
rank with. Breaking them is an extraction change, not a ranking one.

### 6.3 Six more rejected levers

| lever | measured result |
|---|---|
| A bigger cross-encoder | ruled out: the objective is point-wise, not the model's size |
| More retrieved slots / a wider context | reaches more evidence (recall@10 0.310 → recall@30 0.440, inside that sweep's own pool-120 run) and the answer cites **less** of it (0.70–0.90 → 0.538) |
| Query analysis / decomposition | 12 of 13 cross-document questions already retrieve every document they need |
| Two-hop citation expansion | +81 document pairs of reach and **worse** results; the hop seeds on documents that already cite the far one |
| Reranker `max_length` 256 | a third faster, costs 3 cross-document questions at k=10 |
| Raising the 4 000-token context ceiling | truncates 12 of 30 questions and has **never** cut an expected passage; `cited` is 30/30 at both budgets |

### 6.4 Four defects that only measurement found

- **Chunking was metadata-aware**, so chunk boundaries were a function of the document's own
  id: `CHUNK_SIZE=512` really produced **390**, and re-uploading a file re-chunked it
  differently. A true 512 then measured *worse*, so 390 — the accident's own value — was kept
  deliberately, and 26 of 44 documents reproduce their original chunk count exactly.
- **`model_copy(update=...)` is an unvalidated write.** The citation retriever set
  `source="citation"`, which neither model admitted, so `POST /chat` returned 500 the moment a
  cited marker named a citation-only chunk — for the entire life of that feature. A `Literal`
  says nothing about what a field holds at runtime.
- **The file hash was computed one stage too late to reject anything.** It ran in the *parse*
  stage, inside the worker, so by the time it existed the upload had been accepted and the
  duplicate already was a document. It now runs at upload, on the bytes in hand.
- **A free tier has a second ceiling.** After pacing to the documented 15 requests/minute,
  ~570 calls in a day hit an undocumented 500/day cap whose retry delay was 18h49m — and the
  retry logic, which capped its wait at 70 s, burned four of them per chunk on a hopeless
  call. A 429 is now classified by *what the provider says is exhausted* before deciding to
  wait.

## 7. Engineering practices

- **Multi-tenancy** on every row, point and node, and **mutation-verified**: removing the
  tenant filter from the citation hop fails tests, rather than silently leaking.
- **Auth** with opaque API keys (`secrets` + SHA-256 + `hmac.compare_digest`, no new
  dependency). A request's tenant *is* its key. A credential that cannot be resolved is 401
  and never the default tenant; a deployment that cannot verify keys answers **503** — auth
  fails **closed**.
- **Per-tenant quotas** on `/chat` and `/upload` as fixed windows in Postgres, one atomic
  `INSERT … ON CONFLICT … RETURNING`, verified by 20 concurrent increments losing nothing.
  Quotas fail **open** — the mirror image of auth, on purpose: a counter outage must not
  become an availability outage.
- **Graceful degradation**: one dead retriever is survived and named in the response; *every*
  retriever failing still raises, because a failed retriever reporting zero results reads
  exactly like one that found nothing.
- **CI** runs the suite against real Postgres, Qdrant and Neo4j service containers, applies
  migrations from empty, and **fails the build on an unexpected skip** — 21 fixtures skip
  silently when a database is unreachable, so a green run could otherwise prove nothing.

## 8. Limitations, stated

1. **No entity-to-entity edges** with the default local extractor, so graph traversal is
   inert. Only the citation graph joins documents.
2. **The graph does not improve the shipped answer** (§6.1). It is measured, recorded, and
   not yet solved.
3. **Cross-document answer quality is weak**: the expected passage reaches the context for 10
   of 29 expectations, and is cited for 7.
4. **Both golden sets still await human review.** They were built by measurement against the
   PDFs, and a review of the three most fragile expectations found **two were set defects**
   (one named a section heading, one named a reporter's syllabus rather than the opinion) that
   the system had answered correctly. The numbers should be read with that in mind.
5. **Faithfulness and relevancy are judged by an LLM** of the same family as the generator.
   They are reported because they are informative, not because they are independent.
6. **No OCR** (scanned PDFs are not read), **no conversation memory** (each question is
   independent), and **no deployment** — it runs locally under Compose only.
7. **29 pyright errors remain** in pre-Phase-2 code and the Streamlit frontend; new modules
   are clean, and the ratchet prevents regressions rather than claiming a clean slate.

## 9. Where the evidence is

| | |
|---|---|
| Run the retrieval harness | `cd backend && python -m evaluation.run --golden evaluation/golden_set_corpus.json` (free, no LLM) |
| Re-score any recorded run | `python -m evaluation.rescore` — refuses to report unless every figure reproduces |
| Is there anything in the graph? | `python -m evaluation.graph_diagnostics` (eight checks, thresholds fixed in the file) |
| How much of the graph's output is a tie? | `python -m evaluation.graph_ties` |
| Compare scoring formulas | `python -m evaluation.graph_scoring` |
| Every recorded measurement | `backend/evaluation/*.json` |
| Why each decision was made | 46 ADRs, each naming the measurement that settled it |
