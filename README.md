# Knowledge Graph RAG System

Upload PDFs and ask questions about them. The system searches a vector database and a knowledge graph together, then answers with citations to the source documents.

Retrieval and answer quality are **measured**, not asserted: two golden sets and a harness that re-scores any recorded run without calling an LLM — see [Retrieval quality](#retrieval-quality).

## Features

- **PDF ingestion:** parses, cleans and chunks uploaded PDFs.
- **Vector search:** stores chunk embeddings in Qdrant.
- **Knowledge graph:** entities are extracted from each chunk into Neo4j, alongside a citation graph built from the arXiv ids, DOIs and case citations found in the text. The default extractor runs locally on the CPU and finds **entities only**; relationships need `EXTRACTION_PROVIDER=llm` (see Limitations).
- **Hybrid retrieval:** runs vector, keyword (BM25) and graph search in parallel, then merges them with reciprocal rank fusion.
- **Cited answers:** generates answers with Gemini or OpenAI and links them back to their sources.
- **Graph view:** explores the extracted entities, and their relationships where the LLM extractor built them, in an interactive Streamlit page.
- **A UI that shows its work:** four pages - the corpus at a glance, documents with the status of each ingestion stage behind every row, questions whose retrieved passages appear before the answer is written, and the entity graph. Answers stream; a document can be deleted from all three stores from the page that lists it.
- **Local embeddings:** can use BGE embeddings on your own machine, with no embedding API costs.
- **Tenants:** an API key decides whose documents a request can see, and every store is scoped by it.

## How it works

```text
                   +-------------------+
   Browser ------> | Streamlit  :8501  |
                   +---------+---------+
                             | HTTP
                   +---------v---------+
                   | FastAPI    :8000  | ------> Gemini or OpenAI
                   +--+------+------+--+
                      |      |      |
      +---------------+      |      +---------------+
      |                      |                      |
+-----v----------+   +-------v-------+   +----------v----+
| Postgres :5433 |   | Qdrant  :6333 |   | Neo4j   :7687 |
| documents,     |   | chunk         |   | entities and  |
| chunks, stages |   | embeddings    |   | relationships |
+----------------+   +---------------+   +---------------+
```

Postgres is the system of record. Qdrant and Neo4j are search indexes built from the same chunks.

**When you upload a PDF:**

The upload returns at once with a document ID. A background worker then processes the file:

1. The text is extracted, cleaned and split into chunks. The document and its chunks are saved in Postgres.
2. Each chunk is embedded and stored in Qdrant.
3. Entities are extracted from each chunk and stored in Neo4j. By default this runs **locally on the CPU** with [GLiNER](https://github.com/urchade/GLiNER) (`EXTRACTION_PROVIDER=gliner`): no API, no quota, no cost, and the same answer for the same text every time — but entities only, since GLiNER has no relation head. `EXTRACTION_PROVIDER=llm` asks an LLM instead, which also returns relationships, at one API call per chunk.

Postgres records each step's status (`parse`, `chunk`, `embed`, `extract`) and its error, if any. A failed job is retried twice, 30 and 60 seconds later, and the retry skips the steps that already finished. The worker's jobs are kept in Postgres too, using [Procrastinate](https://procrastinate.readthedocs.io/), so a job interrupted by a crash or restart is picked up again within about a minute.

**When you ask a question:**

1. Three searches run in parallel: vector similarity and BM25 keyword search in Qdrant, and a graph search in Neo4j that finds the entities named in the question and the chunks that mention them or their neighbours.
2. A fourth search follows them: the best few documents of the dense list are expanded along the citation graph, and the papers they cite are searched too.
3. The four ranked lists are merged with reciprocal rank fusion, so a chunk that several searches find rises to the top.
4. A cross-encoder rereads the leading candidates against the question and reorders them. It is the largest single stage of a question, and the one that changed the measured numbers most.
5. The surviving chunks are built into numbered context blocks and sent to the LLM.
6. The answer is returned with citations, every `[n]` marker is checked against the passage it points at, and the response says how many of the chunks each search found.

Both paths — ingestion and query — are drawn message by message, with the shipped figures, in
[`docs/data-flow.png`](docs/data-flow.png), or as two halves that are easier to read on a screen:
[ingestion](docs/data-flow-part1-ingestion.png) and [answering a question](docs/data-flow-part2-query.png).
The Mermaid sources sit beside them.

## Tech stack

| Area | Tools |
|---|---|
| API | FastAPI, Uvicorn |
| Frontend | Streamlit, pyvis |
| Document processing | LlamaIndex, pypdf |
| Database | PostgreSQL 18, SQLAlchemy 2.0, Alembic, psycopg 3 |
| Vector database | Qdrant 1.20 (vectors and BM25) |
| Graph database | Neo4j 2026.10 Community |
| LLM | Gemini or OpenAI |
| Embeddings | BGE (sentence-transformers), OpenAI or Gemini |
| Entity extraction | GLiNER on the CPU (default), or an LLM |
| Tests | pytest |
| Containers | Docker Compose (five services) |
| CI | GitHub Actions |

## Prerequisites

- Python 3.12
- Docker, with Compose v2.24 or newer for `docker compose up`
- A [Gemini API key](https://aistudio.google.com/apikey) or a paid OpenAI API key
- About 7 GB of free disk space for the Python packages, because the install includes PyTorch

## Setup

### 1. Get the code and install dependencies

```bash
git clone https://github.com/adi-mauryaji/KNOWLEDGE-GRAPH-RAG-SYSTEM.git
cd KNOWLEDGE-GRAPH-RAG-SYSTEM

python3.12 -m venv .venv312
source .venv312/bin/activate    # Windows: .venv312\Scripts\activate
pip install -r backend/requirements.txt
deactivate
```

The frontend gets an environment of its own, and this is not optional: Streamlit 1.68
needs `starlette>=0.46`, and FastAPI 0.115 holds it below 0.39. One `pip install` with
both requirement files in it breaks whichever is resolved second.

```bash
python3.12 -m venv .venv-frontend
source .venv-frontend/bin/activate
pip install -r frontend/requirements.txt
deactivate
```

### 2. Create the `.env` file

```bash
cp .env.example .env
```

Open `.env` and set the lines below. Replace a line if it already exists, and add it if it doesn't.

**Option A: Gemini with local BGE embeddings**

```bash
GEMINI_API_KEY=your-gemini-key
NEO4J_PASSWORD=choose-a-password
POSTGRES_PASSWORD=choose-another-password
APP_PROFILE=local-free
```

`local-free` is the default profile. It uses Gemini for answers and entity extraction, BGE embeddings on your machine, and the Qdrant collection `documents_bge`.

Gemini has a free tier, but Google may use free-tier data to improve its products, so don't upload confidential documents on it. The BGE model (about 130 MB) downloads the first time it's used.

**Option B: OpenAI (paid)**

```bash
OPENAI_API_KEY=your-openai-key
NEO4J_PASSWORD=choose-a-password
POSTGRES_PASSWORD=choose-another-password
APP_PROFILE=paid
```

**Other OpenAI-compatible providers:** to send answers and entity extraction to another API with an OpenAI-compatible endpoint, such as Groq, OpenRouter or a local Ollama, set `LLM_PROVIDER=openai`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_CHAT_MODEL` and `EXTRACTION_MODEL`. Embeddings still follow `EMBEDDING_PROVIDER`.

Keep `.env` in the project root. Git ignores it, so your keys stay out of the repository.

### 3. Create the database containers

Run this once. Use the same `NEO4J_PASSWORD` and `POSTGRES_PASSWORD` you set in `.env`. The Neo4j password must be at least 8 characters long.

```bash
docker run -d --name kg-rag-qdrant \
  -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 \
  -v qdrant_storage:/qdrant/storage \
  qdrant/qdrant:v1.20.3

docker run -d --name kg-rag-neo4j \
  -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
  -e NEO4J_AUTH=neo4j/choose-a-password \
  -v kg_rag_neo4j_data:/data -v kg_rag_neo4j_logs:/logs \
  neo4j:2026.10.2-community

docker run -d --name kg-rag-postgres \
  -p 127.0.0.1:5433:5432 \
  -e POSTGRES_USER=kgrag -e POSTGRES_DB=kgrag \
  -e POSTGRES_PASSWORD=choose-another-password \
  -v kg_rag_postgres:/var/lib/postgresql \
  postgres:18
```

All three databases accept connections from your own machine only. Postgres listens on port 5433, so it doesn't clash with another Postgres on the usual 5432. The app needs Qdrant 1.20 or newer for BM25 and Neo4j 2026.09 or newer for its graph queries.

**Upgrading from an earlier version of this project:** documents indexed before these versions don't have the tenant field the searches now filter on, and the graph has a new shape. Delete those documents, recreate the Qdrant and Neo4j containers with the lines above (the old containers can stay stopped), and upload the documents again.

### 4. Create the tables

Run this once now, and again whenever you pull code with new files in `backend/migrations/versions/`:

```bash
source .venv312/bin/activate
cd backend
alembic upgrade heads
```

This creates the app's tables and the job queue's tables. The backend refuses to start if they are missing or out of date, and tells you to run this command.

## Run the project

**1. Start the databases.** Skip this right after creating the containers, because they're already running.

```bash
docker start kg-rag-qdrant kg-rag-neo4j kg-rag-postgres
```

Neo4j can take around 30 seconds to become ready.

**2. Start the backend in a new terminal.** Run it from `backend/`.

```bash
source .venv312/bin/activate
cd backend
uvicorn main:app --reload
```

**3. Start the frontend in a second terminal.** Run it from `frontend/`, with the
frontend's own environment. Running it from the repository root instead would leave
`.streamlit/config.toml` unread, and the app unthemed.

```bash
source .venv-frontend/bin/activate
cd frontend
streamlit run app.py
```

The worker that processes uploads runs inside the backend, so these two terminals are all you need. To run it as a separate process instead, for example to process several uploads in parallel on more machines, set `RUN_WORKER_IN_API=false` in `.env` and start one or more workers from `backend/`:

```bash
python worker.py
```

**4. Open the app.**

| Service | URL |
|---|---|
| Web app | http://localhost:8501 |
| API docs | http://localhost:8000/docs |
| Backend health check | http://localhost:8000/health |
| Neo4j Browser | http://localhost:7474 |
| Qdrant dashboard | http://localhost:6333/dashboard |

**To stop the project:** press `Ctrl+C` in both terminals, then run:

```bash
docker stop kg-rag-qdrant kg-rag-neo4j kg-rag-postgres
```

Your data stays in the Docker volumes.

## Run it in Docker instead

One command for the whole project - the three databases, the API and the UI:

```bash
docker compose up -d --build
```

Then open http://localhost:8501. `docker compose logs -f backend` follows the API, and
`docker compose down` stops everything; the data stays in the volumes.

Things worth knowing:

- **It uses the same volumes as the setup above**, by name, so documents already ingested
  are still there. On a machine that has never run this project they are created empty.
- **Moving over from the hand-made containers of step 3:** Compose uses the same container
  names, so remove the old ones first. The data is in the volumes, not the containers, so
  nothing is lost.

  ```bash
  docker stop kg-rag-qdrant kg-rag-neo4j kg-rag-postgres
  docker rm kg-rag-qdrant kg-rag-neo4j kg-rag-postgres
  ```
- **`.env` is read from this directory** and handed to the backend, so Docker and
  non-Docker runs share one configuration. `NEO4J_PASSWORD` and `POSTGRES_PASSWORD` have to
  be set in it, or Compose stops and says which one is missing. Nothing is copied into an
  image: no key is ever in a layer.
- **The first build downloads about 700 MB** of Python packages, most of it PyTorch (a
  196 MB CPU-only wheel), and takes a few minutes. The images come out at about 2.5 GB
  for the backend and 1.1 GB for the frontend.
- **The first start then downloads the embedding model** (129 MB) before the API answers
  anything, because the embedder is built at startup, and the first question downloads the
  reranker (88 MB). Both go into the `kg_rag_model_cache` volume and are never downloaded
  again, so a later start is about 20 seconds. On the first run `docker compose up -d`
  looks like it has hung: it is waiting for the backend to report healthy before starting
  the UI, and the health check allows ten minutes for exactly this. `docker compose logs -f
  backend` shows where it is.
- **The migrations run on their own.** The backend waits for all three databases, runs
  `alembic upgrade heads`, and only then starts. The waiting is
  `docker/wait_for_services.py`, because the API's own startup has no retry: it calls
  `init_qdrant`, `init_neo4j` and `check_schema` once each and exits if one fails.
- **Everything is published to 127.0.0.1** only. The API has no authentication, so these
  ports do not belong on a network anyone else can reach.
- **The worker runs inside the API container**, as it does outside Docker. To give it a
  container of its own, set `RUN_WORKER_IN_API=false` in `.env` and start it with
  `docker compose --profile worker up -d`.
- **Uploaded PDFs live in the `kg_rag_uploads` volume**, not in `backend/uploads/`. Documents
  ingested before the move keep working, because nothing reads the file again after
  ingestion, but their original PDF is not in the volume.

The tests ship inside the image, so the suite can be run against the Compose databases:

```bash
docker compose exec backend python -m pytest tests/unit -q
```

Three of them skip there: `test_pdf_loader.py` needs two corpus PDFs, which are gitignored
and therefore not in the image.

## Using the app

1. **Upload:** add a PDF. It's processed in the background; click **Refresh** to see its status in the list. Large PDFs take longer because every chunk is embedded and then read for entities, one at a time — about a second a chunk on a laptop CPU with the default local extractor.
2. **Chat:** ask a question about your documents and check the citations under the answer.
3. **Graph:** generate an interactive view of the extracted entities, with relationship edges if they were extracted by `EXTRACTION_PROVIDER=llm`.

### Filling the graph for documents you already uploaded

If documents were ingested with `SKIP_EXTRACTION=true`, or before the local extractor existed,
their chunks are in Postgres and Qdrant but the graph is empty. Run the missing step on its own
instead of re-uploading (which would re-embed everything and give every document a new ID):

```bash
cd backend
python backfill_graph.py --dry-run     # what it would extract, per document
python backfill_graph.py               # every document that is missing entities
python backfill_graph.py --doc <id> --force   # one document again, from scratch
```

It is safe to interrupt and safe to re-run: a chunk whose entities are already in the graph is
not extracted twice.

## Tenants and API keys

Every document, chunk, vector and graph node carries a `tenant_id`, and a request's tenant
comes from its API key:

```bash
cd backend
python manage_keys.py create acme --label "Acme web app"   # prints the key once
python manage_keys.py list                                 # prefixes, never keys
python manage_keys.py revoke 66de65f0918c                  # by prefix, effective at once
```

With only the containers running, the same command works inside the backend:
`docker compose exec backend python manage_keys.py list`.

A key looks like `kgr_<prefix>_<secret>` and is sent as `Authorization: Bearer <key>`. Only
its SHA-256 hash is stored, so the key cannot be read back out of the database — if it is
lost, revoke it and mint another. The `prefix` is a lookup handle, not a secret: it is what
`list` and `revoke` use.

`AUTH_REQUIRED` decides what happens to a request that carries no key at all:

| `AUTH_REQUIRED` | No key | Valid key | Unknown, revoked or unsupported credentials |
|---|---|---|---|
| `false` (default) | `DEFAULT_TENANT_ID` | its tenant | `401` |
| `true` | `401` | its tenant | `401` |

So the single-user demo keeps working with no key, and a key with a typo in it is always
refused rather than quietly served the default tenant's documents. Turn `AUTH_REQUIRED=true`
on before anyone but you can reach the API; documents uploaded before that belong to
`default`, so a key minted for `default` still sees them. `/health` is not tenant-scoped, so
the container's health check needs no key.

To give the Streamlit UI a key, set `BACKEND_API_KEY` in `.env`.

## API

The base URL is `http://localhost:8000`. Full request and response details are at `/docs`,
where the **Authorize** button sends the bearer key.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Checks that the backend is running |
| `POST` | `/api/v1/upload` | Queues a PDF for processing (form field: `file`). Returns `202` with `doc_id` and `job_id` |
| `GET` | `/api/v1/documents` | Lists documents, newest first |
| `GET` | `/api/v1/document/{doc_id}` | One document with the status and error of each step and its latest job |
| `DELETE` | `/api/v1/document/{doc_id}` | Deletes a document and its data (`doc_id` must be a UUID) |
| `POST` | `/api/v1/chat` | Answers a question with citations |
| `GET` | `/api/v1/graph` | Returns graph data (optional: `doc_id`, `entity_type`, `limit`) |

```bash
curl -X POST http://localhost:8000/api/v1/upload -F "file=@paper.pdf"

curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main contribution of this paper?", "top_k": 5}'

# the same two, as a tenant (required once AUTH_REQUIRED=true)
curl -X POST http://localhost:8000/api/v1/upload \
  -H "Authorization: Bearer $KGRAG_KEY" -F "file=@paper.pdf"
```

In a chat request, `query` can be up to 500 characters, `top_k` can be 1 to 20 (default 5), an optional `doc_ids` list limits every search to specific documents, and `include_graph_context: false` leaves out the graph search. `vector_weight` is accepted but ignored, because rank fusion replaced weighted scores.

## Configuration

Settings are read from `.env`. These are the ones you're most likely to change:

| Setting | Default | Purpose |
|---|---|---|
| `APP_PROFILE` | `local-free` | `local-free` (Gemini + local BGE) or `paid` (OpenAI). Sets the defaults of the next three settings; a value you set yourself wins |
| `LLM_PROVIDER` | `gemini` (`paid`: `openai`) | `openai` or `gemini` |
| `EMBEDDING_PROVIDER` | `bge` (`paid`: `openai`) | `openai`, `bge` or `gemini` |
| `COLLECTION_NAME` | `documents_bge` (`paid`: `documents`) | Qdrant collection name |
| `EMBEDDING_DIMENSION` | `1536` | Used only for an embedding model the code doesn't know. Known models set their own size, which is 384 for the default BGE model |
| `GEMINI_API_KEY` | empty | Needed for Gemini |
| `GEMINI_CHAT_MODEL` | `gemini-3.5-flash-lite` | Gemini model for answers and entity extraction |
| `OPENAI_API_KEY` | empty | Needed for OpenAI or another OpenAI-compatible API |
| `OPENAI_BASE_URL` | empty | Address of an OpenAI-compatible API. Empty means OpenAI itself |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | OpenAI model for answers |
| `EXTRACTION_MODEL` | `gpt-4o-mini` | OpenAI model for entity extraction, when `EXTRACTION_PROVIDER=llm` |
| `EXTRACTION_PROVIDER` | `gliner` | Who reads the entities out of a chunk. `gliner`: a local CPU model — free, offline, repeatable, entities only. `llm`: one API call per chunk, entities *and* relationships |
| `GLINER_MODEL` | `gliner-community/gliner_medium-v2.5` | The weights. Apache-2.0, 843 MB, downloaded on first use into the Hugging Face cache, then loaded at startup by whichever process ingests, so no upload pays for it |
| `GLINER_THRESHOLD` | `0.35` | How confident a span must be to become an entity. Measured on this corpus against the same chunks' LLM extraction |
| `GLINER_MAX_ENTITIES_PER_CHUNK` | `20` | Entities kept per chunk, best score first. `0` for no cap |
| `GLINER_THREADS` | `0` | CPU threads for the model. `0` means one per core; lower it to leave the machine usable |
| `HF_HUB_OFFLINE` | `0` | Read by `huggingface_hub`, not by this app, so `docker compose` passes it through but a local `uvicorn` needs it exported. Every model load otherwise asks huggingface.co for a newer revision first, about 1–1.7 s even when the file is already cached. `1` loads from the cache alone — and so fails instead of downloading a model that isn't there yet, which is why it's off until the models have been fetched once |
| `NEO4J_PASSWORD` | `password` | Must match the Neo4j container |
| `POSTGRES_PASSWORD` | `password` | Must match the Postgres container |
| `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_USER`, `POSTGRES_DB` | `localhost`, `5433`, `kgrag`, `kgrag` | Where Postgres runs |
| `POSTGRES_URL` | empty | A full connection URL, for example from a hosted Postgres. When set, it's used instead of the five settings above |
| `CHUNK_SIZE` | `390` | Chunk size, in tokens |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `MIN_RELEVANCE_SCORE` | `0.5` | Lowest cosine similarity a vector search result needs |
| `RRF_K` | `60` | Rank fusion constant: a higher value flattens the difference between first and later ranks |
| `RRF_WEIGHT_VECTOR` | `1.0` | Weight on the dense list in rank fusion |
| `RRF_WEIGHT_KEYWORD` | `1.0` | Weight on the BM25 list |
| `RRF_WEIGHT_GRAPH` | `0.1` | Weight on the graph list; `1.0` is plain RRF and `0` leaves it out. Low by default because the graph ranks worse than the other two and at equal weight its agreement reached rank 1 — `python -m evaluation.run --graph-weight 1,0.25,0.1,0` re-measures it |
| `RERANKER` | `cross-encoder` | `cross-encoder` or `passthrough`, which keeps the fused order. An unknown name fails at startup rather than quietly reranking nothing |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Downloaded once (88 MB) and loaded at startup, so no question pays for it |
| `RERANKER_TOP_N` | `40` | Candidates the cross-encoder scores. Cost is linear in this and it is the slowest stage of a question: about 60 ms a candidate on a laptop with no GPU. The tail keeps the fused order below the scored ones, so a lower value can only reorder less, never drop a result |
| `RERANKER_BATCH_SIZE` | `16` | Pairs per forward pass. Measured on 40 real candidates, every value from 8 to 64 lands within 13% of the others, so this is not the knob to reach for |
| `RERANKER_MAX_LENGTH` | `512` | Tokens a (question, passage) pair is cut to. Lower is markedly faster - 256 nearly halves the stage - but a passage scored on half of itself is scored differently, so this one changes results and not only speed |
| `SKIP_EXTRACTION` | `false` | Skips the graph step entirely |
| `EXTRACTION_MAX_TOKENS` | `4000` | Output limit per extraction call. Thinking models need room before the JSON starts |
| `EXTRACTION_CONCURRENCY` | `5` | Extraction calls running at once for one document, when `EXTRACTION_PROVIDER=llm`. Lower it if a free tier returns rate-limit errors. The local model ignores it and runs one chunk at a time, because its forward pass already uses every core |
| `EXTRACTION_RPM` | `15` | Extraction calls per minute the backend allows itself, `0` for no limit. The Gemini free tier gives 15/min for `gemini-3.5-flash-lite` |
| `EXTRACTION_RETRIES` | `3` | Retries after a 429, waiting as long as the provider asks |
| `EXTRACTION_SKIP_REFERENCES` | `true` | Skip entity extraction on bibliography chunks. They stay in Qdrant and stay findable by dense and BM25 search; only the graph skips them |
| `EXTRACTION_REFERENCE_MARKERS` | `3` | Citation markers (`vol.`, `pp.`, `doi:`, `[Online]`, ...) a chunk needs to count as a reference list. `0` disables the filter |
| `EXTRACTION_RETRY_MAX_WAIT` | `70.0` | Longest single wait between those retries, in seconds |
| `AUTH_REQUIRED` | `false` | `true` makes an API key mandatory on every `/api/v1` route. Either way a key that is presented must resolve, so a wrong one is `401` |
| `DEFAULT_TENANT_ID` | `default` | The tenant of a request with no key, while `AUTH_REQUIRED` is `false` |
| `RUN_WORKER_IN_API` | `true` | Runs the upload worker inside the backend. Set to `false` and run `python worker.py` to keep them separate. It also decides which process loads the entity model at startup: the backend while the worker is inside it, the worker once it isn't — an API that never ingests doesn't hold weights it will never use |
| `UPLOAD_DIR` | `/app/uploads` | Folder for uploaded PDFs, kept as `<tenant>/<doc_id>.pdf`. Use `uploads` when running locally |
| `MAX_FILE_SIZE_MB` | `50` | Largest PDF the upload accepts |

The frontend reads two settings from its environment: `BACKEND_API_URL`, which defaults to `http://localhost:8000/api/v1`, and `BACKEND_API_KEY`, which is empty by default and is sent as a bearer key on every call when set.

**If you change the embedding model:** existing vectors won't match the new size, and the backend will refuse to start. Set a new `COLLECTION_NAME`, or delete the old collection, and upload your documents again.

## Tests

```bash
source .venv312/bin/activate
cd backend
python -m pytest tests/unit -q
```

The tests don't need API keys. When the `kg-rag-postgres` container is running, the repository tests also run against Postgres, in a separate `kgrag_test` database. Otherwise those tests are skipped.

### Continuous integration

`.github/workflows/ci.yml` runs on every push: the whole suite against Postgres, Qdrant and
Neo4j service containers on the versions `docker-compose.yml` pins, the Alembic migrations
applied to an empty database, and pyright. It needs no secrets, because nothing in the suite
calls an LLM. Two parts of it are deliberate:

- **An unexpected skip fails the build.** Every database fixture skips when it cannot
  connect, so an unreachable Qdrant would otherwise leave the run green while proving
  nothing. The only skips allowed are the three `test_pdf_loader.py` tests above.
- **pyright is a ratchet.** The tree reports 29 errors today and the build fails if that
  number grows, so a new type error cannot arrive unnoticed while the old ones are worked
  through.

## Retrieval quality

`backend/evaluation/` scores dense, BM25, graph and fused retrieval on a golden set of questions,
so a retrieval change can be judged on numbers. It calls no LLM.

```bash
cd backend
python -m evaluation.run --list-corpus   # the ingested documents, for writing the golden set
python -m evaluation.run                 # recall@k, MRR, hit rate and precision per strategy
```

A run with the graph on starts with a `graph coverage` line: how many of each document's chunks
actually have entities in Neo4j. A chunk whose extraction failed is still found by dense and BM25
but has no node in the graph, so a thin graph looks exactly like a weak graph retriever — read that
line before trusting any graph number under it.

See [backend/evaluation/README.md](backend/evaluation/README.md) for the golden set format and
what the numbers mean.

## Project structure

```text
.
├── backend/
│   ├── main.py             # FastAPI app and startup connections
│   ├── bootstrap.py        # Builds the adapters and services once at startup
│   ├── core/ports.py       # Interfaces the services depend on
│   ├── api/routes/         # Upload, document, chat and graph endpoints
│   ├── services/           # Ingestion, chat and citation logic
│   ├── db/                 # Postgres tables, document repository, API key store
│   ├── migrations/         # Alembic migrations (alembic upgrade heads)
│   ├── jobs/               # Job queue (Procrastinate) and the upload task
│   ├── storage/            # File storage for uploaded PDFs (local folder)
│   ├── worker.py           # Optional separate worker process
│   ├── manage_keys.py      # Mint, list and revoke API keys (operator CLI)
│   ├── backfill_graph.py   # Extract entities for documents already ingested (operator CLI)
│   ├── api/tenancy.py      # Which tenant a request is: the bearer key, resolved
│   ├── ingestion/          # PDF loading, text cleaning, chunking
│   ├── embeddings/         # OpenAI, BGE and Gemini embedders
│   ├── vector_store/       # Qdrant client and vector search
│   ├── graph/              # Neo4j client, entity extraction (local or LLM), graph building and search
│   ├── retrieval/          # Hybrid retrieval, reranking, context building
│   ├── llm/                # Gemini and OpenAI clients, prompts
│   ├── models/             # Pydantic models
│   ├── utils/              # Settings and logging
│   ├── evaluation/         # Retrieval eval harness and the golden set
│   └── tests/unit/         # Unit tests
├── frontend/
│   ├── app.py              # Entry point: page config, navigation, backend check
│   ├── app_pages/          # Overview, Documents, Ask and Graph
│   ├── components/         # The pyvis graph drawing
│   ├── utils/              # The API client and its cached reads
│   ├── tests/              # The four pages, headless and with no backend
│   └── .streamlit/         # The theme: fonts, colours, light and dark
├── docker/                 # Dockerfiles, the readiness wait and the entrypoint
├── docker-compose.yml      # The five services, one command
├── .github/workflows/      # CI: the suite against real databases, on every push
└── .env.example            # Configuration template
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Router.__init__() got an unexpected keyword argument 'on_startup'` | A package version doesn't match the pinned one. Activate the virtual environment and run the `pip install` command again. |
| `ValidationError` for `LLM_PROVIDER` or `EMBEDDING_PROVIDER` | The line in `.env` still has extra text after the value. Replace it as shown in [Create the `.env` file](#2-create-the-env-file). |
| Connection error when the backend starts | Run `docker ps` to check that both containers are up. If Neo4j just started, wait about 30 seconds and try again. |
| Neo4j `Unauthorized` error | `NEO4J_PASSWORD` doesn't match the password the Neo4j data volume was created with. Changing `NEO4J_AUTH` later doesn't update an existing volume. |
| Neo4j syntax error near `SEARCH` or `CYPHER 25` | The Neo4j container is older than 2026.09. Create it with the image in [Create the database containers](#3-create-the-database-containers). |
| Qdrant error about a text query or `using` | The Qdrant container is older than 1.20. Create it with the image in [Create the database containers](#3-create-the-database-containers). |
| `RuntimeError` about the collection dimension | The embedding model changed. See [Configuration](#configuration). |
| `Postgres is not reachable` when the backend starts | Run `docker start kg-rag-postgres`. If port 5433 is taken, map another port in `docker run` and set `POSTGRES_PORT`. |
| `Database schema is at revisions ...` | Run `alembic upgrade heads` from `backend/`. |
| A document stays at `processing` | Open `GET /api/v1/document/{doc_id}`. If no step is running and the job is `todo`, no worker is running: start the backend with `RUN_WORKER_IN_API=true`, or run `python worker.py`. A failed job waits 30 or 60 seconds before its retry. |
| Postgres `password authentication failed` | `POSTGRES_PASSWORD` doesn't match the password the Postgres data volume was created with. |
| Gemini model error | Set `GEMINI_CHAT_MODEL` in `.env` to a model that's currently available. |
| Connection error on a Streamlit page | Make sure the backend is running. If it's on another address, set `BACKEND_API_URL`. |
| `401 unknown or revoked API key` | The key is not in `python manage_keys.py list`, or its state is `revoked`. Mint a new one; a lost key cannot be recovered, only replaced. |
| `401 an API key is required` | `AUTH_REQUIRED=true` and the request carried no key. Send `Authorization: Bearer <key>`, or set `BACKEND_API_KEY` for the Streamlit UI. |
| `503 this deployment cannot verify API keys` | The app started without a key store, so a key cannot be checked and the request is refused rather than served as the default tenant. Normally means `main.py` was started with a hand-built `app.state`. |
| `401` on every request after turning auth on | Documents uploaded before auth belong to `DEFAULT_TENANT_ID`. Mint a key for that tenant: `python manage_keys.py create default`. |
| `docker compose up`: `container name "/kg-rag-qdrant" is already in use` | The hand-made container of setup step 3 holds that name. `docker rm kg-rag-qdrant kg-rag-neo4j kg-rag-postgres` while they are stopped; the data is in the volumes. |
| `required variable NEO4J_PASSWORD is missing a value` | Compose found no `.env` in the project root, or no `NEO4J_PASSWORD` in it. Neo4j needs at least 8 characters. |
| `kg-rag-backend` logs `Qdrant/Neo4j/Postgres did not become ready` | That database did not come up. `docker compose logs neo4j` says why; Neo4j alone can take a minute on a cold volume, and the wait allows three. |

## Known limitations

- **PDF only, no OCR:** only `.pdf` files are accepted, and scanned PDFs won't produce usable text.
- **Authentication is off by default:** `AUTH_REQUIRED=false` makes every request the default tenant, so run it only on your own machine until you set `AUTH_REQUIRED=true` and mint a key.
- **Reference lists are not extracted:** the graph retriever matches question words against entity names, so a bibliography is the worst input it can get. `1910.01719v1.pdf` is 183 chunks of which 108 are citation entries, and extracting them produced most of its 3132 entities as reference-list author names. With `EXTRACTION_SKIP_REFERENCES` on, those chunks are recorded in Neo4j as skipped rather than extracted, so a deliberate skip never reads as a failed extraction, and the `extract` step says how many were skipped. The chunks stay in Qdrant, so nothing becomes unretrievable — only the graph ignores them. Extraction is also that much faster and uses that much less free-tier quota.
- **Rate limits** (`EXTRACTION_PROVIDER=llm` only; the default local extractor makes no API calls): extraction makes one LLM call per chunk, up to `EXTRACTION_CONCURRENCY` at a time, paced to `EXTRACTION_RPM` calls a minute and retried `EXTRACTION_RETRIES` times when a 429 still gets through. Without that pacing a free-tier key loses most of a document: on 2026-12-05 the graph for `1911.01276v5.pdf` came from 13 of its 94 chunks and nothing retried the other 81. If some chunks still fail, the document completes and the `extract` step shows how many failed. If every chunk fails, the job is retried.
- **No relationships from the local extractor:** GLiNER labels spans and has no relation head, so with the default `EXTRACTION_PROVIDER=gliner` the graph holds entities and the chunks that mention them, and no edges between entities. The graph view then shows nodes without links. `EXTRACTION_PROVIDER=llm` returns relationships, at one API call per chunk.
- **Duplicate uploads:** uploading the same file twice creates two documents.
- **Unused settings:** `DEFAULT_TOP_K` and `DEBUG` currently have no effect. (`VECTOR_WEIGHT` is gone: the `RRF_WEIGHT_*` settings replace it. The `vector_weight` field on `POST /chat` is still accepted and still ignored, so old clients keep working.)
