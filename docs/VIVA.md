# Viva and interview questions — with the measured answers

Twenty-two questions this project should be able to answer, each with the figure or the file
that settles it. Figures are from commit `8d1bbd4` (2026-12-13) on the live 44-document
corpus; every one re-reads for free from `backend/evaluation/`.

Where a question has a trap in it, the trap is named. Three answers are uncomfortable — Q11,
Q16 and Q21 — and they are the ones worth rehearsing, because an examiner who reads the
decision log will find them anyway, and they are better as findings than as omissions.

The wider story is in [`PRESENTATION.md`](PRESENTATION.md); setup is in
[`../README.md`](../README.md).

---

## A · Architecture

**Q1. Why a modular monolith with ports and adapters, instead of microservices or just
writing the code directly?**

Ports and adapters because the components were genuinely expected to be replaced, and they
were: the entity extractor went from an LLM API to a local CPU model by changing one setting
and no service code, and the reranker went from a heuristic to a cross-encoder behind the
same `Reranker` port. A monolith because there is one deployment, one database transaction
boundary that matters, and no team boundary to mirror — microservices would buy coordination
cost and nothing else at this size.

The concrete payoff to quote: the evaluation harness builds the **query side alone** from the
same composition root (`build_retrieval_stack` — no Postgres, no queue, no LLM), so every
measured number comes from the code that serves requests, and rank fusion is never
reimplemented in a test.

18 ports in `backend/core/ports.py`, each under a contract test that fails if a port has no
adapter or if a member is dropped.

---

**Q2. Walk me through what happens when I upload a PDF.**

1. `POST /upload` resolves the tenant from the API key, charges the upload quota, checks the
   file is a PDF and within `MAX_FILE_SIZE_MB`.
2. It hashes the bytes and asks the repository for that hash. A duplicate returns **409** with
   the existing document's `Location` — before any row, blob or job is created.
3. A document row and **four pending stage rows** (`parse`, `chunk`, `embed`, `extract`) are
   written, the blob is stored as `<tenant>/<doc_id>.pdf`, and a job is queued with the
   document id as its lock. The response is **202** with a job id.
4. The worker runs the four stages, recording each one's status and error. Parse, chunk and
   embed run in threads; extract runs the entity model over each chunk, skipping bibliography
   chunks and recording that it skipped them.
5. Citations — arXiv ids, DOIs and legal case citations found in the text — are recorded
   outside the four stages.

**The trap:** "why four stage rows instead of one status column?" Because retry has to resume.
A failed job is retried twice, 30 and 60 seconds later, and the retry skips stages already
`done`. Verified with a `SIGKILL` during extract: the document finished without re-parsing.

---

**Q3. Walk me through a question.**

```
tenant from the API key
  → dense (Qdrant, BGE) ∥ BM25 (Qdrant full-text) ∥ entity match (Neo4j)   concurrent, 40 each
  → citation expansion seeded on the best 3 dense documents
  → weighted reciprocal rank fusion, k=60 (graph 0.1, citation 0.25)
  → cross-encoder reranks the top 40
  → top_k chunks (default 5, max 20) → context under 4 000 tokens, blocks labelled [i] Source | Page
  → LLM → markers resolved to chunks → citation check
```

`POST /chat/stream` is the same pipeline over Server-Sent Events, and sends the retrieved
**sources before the first token** — the retriever already has them while the model is still
writing. The citations and their verification arrive in a final `done` event, because a marker
`[n]` cannot be resolved from half a sentence.

---

**Q4. What happens if a database is down when a question arrives?**

One dead retriever is **survived and named**: the response carries a `degraded` flag and a
warning, and the remaining retrievers answer. *Every* retriever failing still raises an error,
because a failed retriever that reports zero results looks exactly like one that searched and
found nothing — silence there would be a lie. Verified live with Neo4j stopped.

Startup is the opposite: `check_schema` **refuses to start** if Postgres is unreachable or if
the database's migration heads do not match the scripts', rather than serving requests against
a schema nobody has confirmed.

---

**Q5. How is multi-tenancy enforced, and how do you know it works?**

Every port method takes `tenant_id`, and every row, Qdrant point and Neo4j node carries it.
A request's tenant **is** its API key.

The "how do you know" half is the real answer: the claims are **mutation-verified**, not
asserted. Removing the `tenantId` from `:Work` nodes fails 4 tests; dropping the tenant filter
on the citation hop's intermediate document fails 1. And a structural test asserts that
**every `/api/v1` route depends on `get_tenant_id`** — a route that forgets it works perfectly
and silently serves another tenant's data, so nothing else would catch it.

Verified live: one question, two API keys, one deployment — 2 citations for the default
tenant, 0 chunks for the other.

---

## B · Retrieval

**Q6. Why three retrievers? What does each one contribute?**

Measured on the cross-document set, recall@10: dense **0.071**, BM25 **0.238**, graph
**0.107**, citation hop **0.167**. BM25 is the strongest single retriever here, which is not
the fashionable answer — these are technical and legal documents full of exact terms (model
names, case citations, accession numbers) where lexical matching beats a 384-dimension
embedding. Dense carries the paraphrases. The citation hop reaches documents no text search
would rank, because it follows a reference rather than a word.

Fused and reranked they reach **0.345**, so the combination earns its place — but see Q11 for
the graph specifically.

---

**Q7. What is reciprocal rank fusion, and where do the weights come from?**

Each retriever's ranked list contributes `weight / (k + rank)` per chunk, summed across lists,
with `k = 60`. It uses **rank, not score**, which is the point: four retrievers with
incomparable score scales (cosine similarity, BM25, a full-text score, a citation weight) can
still be combined without calibrating any of them.

The weights are **0.1 for the graph and 0.25 for citations**, and the honest answer about them
is that they are *parked, not tuned*. Equal weighting was measured and it let a weak list
damage the top of the ranking — a graph retriever at recall@1 0.18 pulled fused recall@1 from
0.68 to 0.24. Two later sweeps found no value of either weight that is right on both golden
sets: the same 0.1 wins three rank-1 questions on one set and costs the other its only one. So
the answer is probably not a single scalar, and it is recorded as an open question rather than
a number to defend.

---

**Q8. What does the cross-encoder do, and what does it cost?**

Dense and BM25 score a query and a passage independently; a cross-encoder reads them
**together** and scores the pair. It reranks the top 40 candidates and is worth the most of
any single component: 30-question recall@1 goes **0.667 → 0.817**, and cross-document recall@10
goes **0.202 → 0.345** with hit@10 0.357 → 0.643.

The cost is that it is **the largest stage of a question, larger than the LLM**: 1.9–2.1 s of a
3.4–3.8 s answer, 55–56%. It is loaded at startup because the first question used to pay 2.9 s
for the load — 26.5 s on a container with a cold cache, where an 88 MB download landed inside a
user's question.

**The trap:** "why not a bigger reranker?" Measured and ruled out. The loss is not the model's
size, it is that the objective is **point-wise** — each passage is scored alone, so the model
cannot prefer one of two passages from the same document. A bigger point-wise model has the
same blind spot. The fix is a set-level objective, which needs hardware this project does not
have.

---

**Q9. Why is your chunk size 390?**

Because it was a bug first and a decision second, and that is the honest version. Chunking was
metadata-aware: the document's own metadata was counted toward the token budget, so chunk
boundaries were a function of the `doc_id`, `CHUNK_SIZE=512` really produced **390**, and
re-uploading the same file chunked it differently.

After fixing it, a true 512 was measured and was **worse on both golden sets**, so 390 — the
accident's own value — was kept deliberately. It is now deterministic, and 26 of 44 documents
reproduce their original chunk count exactly, which is how the fix was verified rather than
assumed.

---

**Q10. How do you know your retrieval is any good?**

Two golden sets scored by a harness that runs the production code path.

- **30 questions** over 3 papers: shipped recall@1 **0.817**, recall@10 0.883, MRR@10 0.878.
- **14 questions** over 44 documents, 13 of which need two or more documents: shipped
  recall@10 **0.345**, hit@10 **0.643**, recall@1 0.036.

Expectations are matched by **content, not chunk id**, because ids change on every
re-ingestion, and the matcher folds PDF typography — ligatures, curly quotes, line-end hyphens
— on both sides, so plain ASCII in the golden set matches what the PDF actually contains.

Also worth naming: cutoffs are read per question, not only as averages, and `rescore.py`
**refuses to report** unless every figure reproduces from the recorded run.

---

## C · The knowledge graph

**Q11. Does the knowledge graph actually improve your answers?** ← *the one to rehearse*

**No, and it is measured four separate times.**

The graph retriever itself works: recall@10 **0.500** on the 30-question set and **0.107**
cross-document, up from 0.000 when the graph was empty. But the **shipped answer does not
change**: 30-question figures are identical with and without a populated graph, and
cross-document figures are identical but for 0.006 of MRR.

The cause is consistent with everything else measured here: **the cross-encoder was already
recovering whatever the graph supplies.** The loss in this system is point-wise passage
selection, not candidate supply — five ADRs reach that conclusion independently.

What that is worth saying out loud: the project is named after the graph, and the graph is the
component whose value was tested hardest and found smallest. The 14 cross-document questions
were written specifically to **falsify** it — "does this component find anything dense and
BM25 do not already hold?" — and they answered no. Knowing that about your own design, with
numbers, is the result; shipping it unexamined would have been the failure.

---

**Q12. Why does your knowledge graph have no relationships?**

Two reasons, and the second is more interesting than the first.

The shipped extractor is **GLiNER**, a zero-shot span model running on the laptop CPU. It
labels entities and has **no relation head**, so it cannot produce relationships at all. It was
chosen because entity extraction was the only pipeline stage needing an API and the free tier
priced this corpus at **six days** — the local model did the whole corpus in **55.9 minutes
for ₹0**, deterministically. A relation-extraction model was examined and rejected on evidence:
its only published checkpoint declares no licence, it pulls a training-data library into the
backend, and it is a large model on a laptop with no GPU.

The deeper reason: when relationships *were* extracted by an LLM, a diagnostic found **0 of
692 entity relationships joined two documents.** A relationship is extracted inside one chunk,
so both of its endpoints already share a document by construction. An entity relationship can
*never* bridge two documents in this design. That is why a **citation graph** was built
instead — `(:Document)-[:CITES]->(:Work)` for every arXiv id, DOI and case citation found in
the text, whether or not that work is in the corpus, with resolution applied retroactively.
1 596 citation edges over 1 221 works give **91 document→document hops** against 136
ground-truth edges read from the PDFs.

---

**Q13. How does the graph search work?**

The question's words become a Lucene OR query against a full-text index on entity names; the
top 200 candidates are filtered by tenant and cut to the best 10 entities; each contributes to
every chunk that mentions it, and to chunks mentioning its 1-hop neighbours at half weight;
chunk scores are summed and the best are returned.

The part worth volunteering is what was wrong with it until recently. The score ignored how
much of the corpus an entity covers, because the full-text index scores the entity's **name**
as a document of its own:

```
score 5.6028  df 111  digital twin        ← in 111 chunks
score 5.6028  df   1  Digital-Twin        ← in 1
```

Identical weight. And since 68% of entities sit in exactly one chunk, most chunks scored from
a single entity, so the tie-break decided the ranking — and the tie-break was `chunk_id`, a
UUIDv7, which is creation time, which is **the order the PDFs happened to be uploaded in**.
91% of the returned pool shared its score; the largest tie group was 37 of 40.

It now scores `sum(weight · log(1 + N/df))` — textbook IDF, `N` counted in the same query so a
newly ingested document counts immediately, and `df` corpus-wide so a document filter changes
*which* chunks come back but never what an entity is worth.

---

**Q14. That fixed it, then?**

Partly, and the gate written before the run says so. Eleven formulas were compared offline and
nine rejected — using the count of matched entities as a tie-break buys **literally nothing**,
and the only variant that genuinely broke the ties lost recall on both sets. The ties fell only
from 0.91 to 0.86 against a target of 0.40.

The reason has a name now: **entities inside a tie group share their document frequency too**
(eight name variants, all with df 1–2, all at the same full-text score), and a `:MENTIONS` edge
carries no in-chunk frequency and no position — so there is no per-chunk signal left to rank
with. Breaking those ties is an **extraction** change, not a ranking one: mention counts on the
edge, or entity resolution to merge the variants.

What the fix did buy: cross-document graph recall@10 **0.071 → 0.107**, hit@10 0.143 → 0.214,
and it restored a rank-1 hit that the populated graph had previously cost.

---

## D · Evaluation, the LLM, and cost

**Q15. How do you stop the model making things up?**

Four mechanisms, and one measurement for each.

1. **Grounding**: the prompt supplies numbered source blocks and the model is instructed to
   answer only from them. With no retrieved chunks, a fixed refusal is returned **without an
   LLM call**.
2. **Marker resolution**: `[n]` in the answer resolves to the chunk shown at position n, and
   the context builder guarantees markers are contiguous — an oversized chunk is skipped
   rather than ending the context, so a marker can only ever name a chunk the model saw.
3. **A citation check** scores each sentence against the chunk it cites, and reports
   out-of-range markers and weakly supported sentences. Measured: every marker used was
   supported in **14 of 14** cross-document answers, with **0** invented markers.
4. **A control question** in each golden set that has no answer in the corpus. Both are
   refused, 1 of 1 each.

---

**Q16. How did you build the golden sets, and why should I trust them?** ← *rehearse this*

Ground truth was **read out of the PDFs**, not generated: a tool reports how many chunks hold
a candidate phrase, how far into each it sits, and the surrounding text, so a phrase only
becomes an expected answer after the corpus confirms it. Four trap classes are documented from
doing this — a court reporter's syllabus restating a holding, a section heading landing inside
a chunk about something else, a dissent restating a holding in order to *disagree* with it, and
near-duplicate passages on one page.

The honest part: **the sets have not yet had a human review**, and the review of the three
most fragile expectations found **two were defects in the set, not failures of the system** —
one named a section heading, one named the syllabus instead of the opinion. Both had been
scored as misses. So the reported figures are, if anything, slightly pessimistic, and they
should be read as measured-but-unreviewed.

Also stated rather than buried: **faithfulness and relevancy are judged by an LLM of the same
family as the generator.** They are reported because they are informative, not because they
are independent.

---

**Q17. What did you try that did not work?**

Eight levers, built or tuned and then rejected on measurement — the graph (Q11), a bigger
reranker (Q8), query decomposition, two-hop citation expansion, a shorter reranker window, and
the most counter-intuitive one:

**More retrieved slots and a wider context made the answer worse.** Thirty slots instead of
ten reached more evidence (recall@10 0.310 → recall@30 0.440 inside that sweep's own pool-120
run, which is why its recall@10 is not the pool-40 baseline's 0.345; and 10 → 13 of 29 expected
passages in context) and the answer cited **less** of what it was shown — the share of in-context
passages actually cited fell from 0.70–0.90 to **0.538**, twice. So the context budget stayed
at 4 000 tokens and the slot count stayed at ten. More evidence is not more answer.

---

**Q18. What does it cost to run?**

**₹0.** Embeddings are BGE running locally, entity extraction is GLiNER on the CPU, and the
three databases are local containers. Only generation calls an API, on Gemini's free tier.
Both paid paths exist behind the same ports — OpenAI embeddings and OpenAI generation — and
are selected by one profile setting.

The free tier is treated as a budget with two ceilings, which is a lesson rather than a
feature: 15 requests a minute is paced client-side, and a 429 is classified by **what the
provider says is exhausted** before the code decides to wait — because a daily cap arrives
with a retry delay of eighteen hours, and retry logic that caps its wait at 70 seconds will
otherwise burn four attempts per chunk on a hopeless call.

---

## E · Production concerns

**Q19. You have auth and quotas. Why does one fail closed and the other fail open?**

Because they protect different things, and both files say so in their own docstrings.

**Auth fails closed.** A deployment that cannot verify a key answers **503**, and a credential
that cannot be resolved — unknown, revoked, the wrong scheme — is **401 and never the default
tenant**. Serving one tenant's documents under another tenant's credential is worse than
serving nobody.

**Quotas fail open.** If the counter store is unreachable the request is served and the failure
is logged. A quota is a fairness device, not a security boundary; turning a counter outage into
a full outage would make the deployment *less* available than having no quota at all.

Implementation worth a sentence: fixed windows in Postgres, one atomic
`INSERT … ON CONFLICT DO UPDATE … RETURNING count`, so the count returned includes the caller
and two concurrent requests cannot read the same number — verified by 20 concurrent increments
losing nothing. Fixed windows admit a bounded burst across a boundary, which is accepted and
documented rather than paid for with a second round trip on every request.

---

**Q20. How would you deploy and scale this?**

It runs today as five Compose services with the data in named volumes. Scaling, in the order
the measurements justify:

1. **The reranker is 55% of a question**, so the first move is to take it off the request path
   — batch it, or serve it from its own process with a queue.
2. **Stateless API, workers separate.** The worker already runs out-of-process behind one
   setting; the shared-state blocker is gone, so more than one API worker is untested rather
   than unsupported.
3. **Managed stores**: the ports already exist, and a `cloud-free` profile is designed for
   hosted Qdrant, Neo4j and Postgres free tiers.
4. **Quotas per tenant are already in place**, which is what makes a shared deployment safe
   before any of the above.

**The honest answer to "is it deployed?" is no** — it runs locally only, because a VPS costs
money and this project is held to a zero-rupee budget.

---

**Q21. What is the biggest weakness?** ← *rehearse this*

Cross-document answering. For the 14 questions that need two or more documents, the expected
passage reaches the model's context for **10 of 29** expectations and is cited for **7**. The
retrieval ceiling is reached by the cross-encoder at recall@10 0.345; the gap after that is the
reranker's point-wise objective, which cannot choose between two passages in one document.

Second: the component the project is named after does not improve the shipped answer (Q11).

Both are measured, recorded with the evidence, and open. Neither is hidden in the repository.

---

**Q22. If you had two more weeks?**

In the order the measurements point, not in order of interest:

1. **A set-level reranking objective.** Every diagnostic since the first evaluation says the
   loss is point-wise passage selection. This is the one change with evidence behind it, and
   it needs hardware.
2. **Entity resolution.** A conservative estimate found **941** duplicate entity keys, and the
   live graph shows the shape: `Association for Computational Linguistics` is **six nodes over
   76 chunks**, split by line-break hyphens the extractor kept (`As- sociation`, `Asso-
   ciation`). That is both a graph-quality fix
   and the prerequisite for breaking the score ties in Q14.
3. **Mention counts on the `:MENTIONS` edge**, which is the measured blocker for ranking inside
   a tie group.
4. **The human review of both golden sets** (Q16), because every figure above rests on them.
5. A document parser that handles scanned PDFs, since OCR is the one input class the system
   silently cannot read.

What I would **not** do: add features. Eight levers have already been measured and rejected,
and the next honest gain is in the objective and in the data, not in the surface area.
