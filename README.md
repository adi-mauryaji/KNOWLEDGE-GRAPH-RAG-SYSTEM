# Knowledge Graph RAG System

Upload PDFs and ask questions about them. The system searches a vector database and a knowledge graph together, then answers with citations to the source documents.

## Features

- **PDF ingestion:** parses, cleans and chunks uploaded PDFs.
- **Vector search:** stores chunk embeddings in Qdrant.
- **Knowledge graph:** an LLM extracts entities and relationships from each chunk and stores them in Neo4j.
- **Hybrid retrieval:** runs vector and graph search in parallel, then merges and reranks the results.
- **Cited answers:** generates answers with Gemini or OpenAI and links them back to their sources.
- **Graph view:** explores the extracted entities and relationships in an interactive Streamlit page.
- **Local embeddings:** can use BGE embeddings on your own machine, with no embedding API costs.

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
3. An LLM extracts entities and relationships from each chunk, and these are stored in Neo4j.

Postgres records each step's status (`parse`, `chunk`, `embed`, `extract`) and its error, if any. A failed job is retried twice, 30 and 60 seconds later, and the retry skips the steps that already finished. The worker's jobs are kept in Postgres too, using [Procrastinate](https://procrastinate.readthedocs.io/), so a job interrupted by a crash or restart is picked up again within about a minute.

**When you ask a question:**

1. Qdrant and Neo4j are searched in parallel.
2. The results are merged, deduplicated and reranked.
3. The top chunks are sent to the LLM as context.
4. The answer is returned with citations.

## Tech stack

| Area | Tools |
|---|---|
| API | FastAPI, Uvicorn |
| Frontend | Streamlit, pyvis |
| Document processing | LlamaIndex, pypdf |
| Database | PostgreSQL 18, SQLAlchemy 2.0, Alembic, psycopg 3 |
| Vector database | Qdrant |
| Graph database | Neo4j 5.15 Community |
| LLM | Gemini or OpenAI |
| Embeddings | BGE (sentence-transformers), OpenAI or Gemini |
| Tests | pytest |

## Prerequisites

- Python 3.12
- Docker
- A [Gemini API key](https://aistudio.google.com/apikey) or a paid OpenAI API key
- About 7 GB of free disk space for the Python packages, because the install includes PyTorch

## Setup

### 1. Get the code and install dependencies

```bash
git clone https://github.com/adi-mauryaji/KNOWLEDGE-GRAPH-RAG-SYSTEM.git
cd KNOWLEDGE-GRAPH-RAG-SYSTEM

python3.12 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate

pip install -r backend/requirements.txt -r frontend/requirements.txt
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
  -p 6333:6333 -p 6334:6334 \
  -v qdrant_storage:/qdrant/storage \
  qdrant/qdrant

docker run -d --name kg-rag-neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/choose-a-password \
  -v neo4j_data:/data -v neo4j_logs:/logs \
  neo4j:5.15-community

docker run -d --name kg-rag-postgres \
  -p 127.0.0.1:5433:5432 \
  -e POSTGRES_USER=kgrag -e POSTGRES_DB=kgrag \
  -e POSTGRES_PASSWORD=choose-another-password \
  -v kg_rag_postgres:/var/lib/postgresql \
  postgres:18
```

Postgres listens on port 5433, so it doesn't clash with another Postgres on the usual 5432, and only accepts connections from your own machine.

### 4. Create the tables

Run this once now, and again whenever you pull code with new files in `backend/migrations/versions/`:

```bash
source .venv/bin/activate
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
source .venv/bin/activate
cd backend
uvicorn main:app --reload
```

**3. Start the frontend in a second terminal.** Run it from `frontend/`.

```bash
source .venv/bin/activate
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

## Using the app

1. **Upload:** add a PDF. It's processed in the background; click **Refresh** to see its status in the list. Large PDFs take longer because each chunk needs its own LLM call.
2. **Chat:** ask a question about your documents and check the citations under the answer.
3. **Graph:** generate an interactive view of the extracted entities and relationships.

## API

The base URL is `http://localhost:8000`. Full request and response details are at `/docs`.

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
```

In a chat request, `query` can be up to 500 characters, `top_k` can be 1 to 20 (default 5), and an optional `doc_ids` list limits the search to specific documents.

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
| `EXTRACTION_MODEL` | `gpt-4o-mini` | OpenAI model for entity extraction |
| `NEO4J_PASSWORD` | `password` | Must match the Neo4j container |
| `POSTGRES_PASSWORD` | `password` | Must match the Postgres container |
| `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_USER`, `POSTGRES_DB` | `localhost`, `5433`, `kgrag`, `kgrag` | Where Postgres runs |
| `POSTGRES_URL` | empty | A full connection URL, for example from a hosted Postgres. When set, it's used instead of the five settings above |
| `CHUNK_SIZE` | `512` | Chunk size |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `SKIP_EXTRACTION` | `false` | Skips the graph step, so uploads make no LLM calls |
| `EXTRACTION_MAX_TOKENS` | `4000` | Output limit per extraction call. Thinking models need room before the JSON starts |
| `EXTRACTION_CONCURRENCY` | `5` | Extraction calls running at once for one document. Lower it if a free tier returns rate-limit errors |
| `RUN_WORKER_IN_API` | `true` | Runs the upload worker inside the backend. Set to `false` and run `python worker.py` to keep them separate |
| `UPLOAD_DIR` | `/app/uploads` | Where PDFs are saved. Use `uploads` when running locally |

The frontend reads one setting from its environment: `BACKEND_API_URL`, which defaults to `http://localhost:8000/api/v1`.

**If you change the embedding model:** existing vectors won't match the new size, and the backend will refuse to start. Set a new `COLLECTION_NAME`, or delete the old collection, and upload your documents again.

## Tests

```bash
source .venv/bin/activate
cd backend
python -m pytest tests/unit -q
```

The tests don't need API keys. When the `kg-rag-postgres` container is running, the repository tests also run against Postgres, in a separate `kgrag_test` database. Otherwise those tests are skipped.

## Project structure

```text
.
├── backend/
│   ├── main.py             # FastAPI app and startup connections
│   ├── bootstrap.py        # Builds the adapters and services once at startup
│   ├── core/ports.py       # Interfaces the services depend on
│   ├── api/routes/         # Upload, document, chat and graph endpoints
│   ├── services/           # Ingestion, chat and citation logic
│   ├── db/                 # Postgres tables and document repository
│   ├── migrations/         # Alembic migrations (alembic upgrade heads)
│   ├── jobs/               # Job queue (Procrastinate) and the upload task
│   ├── worker.py           # Optional separate worker process
│   ├── ingestion/          # PDF loading, text cleaning, chunking
│   ├── embeddings/         # OpenAI, BGE and Gemini embedders
│   ├── vector_store/       # Qdrant client and vector search
│   ├── graph/              # Neo4j client, entity extraction, graph building and search
│   ├── retrieval/          # Hybrid retrieval, reranking, context building
│   ├── llm/                # Gemini and OpenAI clients, prompts
│   ├── models/             # Pydantic models
│   ├── utils/              # Settings and logging
│   └── tests/unit/         # Unit tests
├── frontend/
│   ├── app.py              # Streamlit home page
│   ├── pages/              # Upload, Chat and Graph pages
│   ├── components/         # Citation display and graph view
│   └── utils/api_client.py # Calls to the backend
└── .env.example            # Configuration template
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Router.__init__() got an unexpected keyword argument 'on_startup'` | A package version doesn't match the pinned one. Activate the virtual environment and run the `pip install` command again. |
| `ValidationError` for `LLM_PROVIDER` or `EMBEDDING_PROVIDER` | The line in `.env` still has extra text after the value. Replace it as shown in [Create the `.env` file](#2-create-the-env-file). |
| Connection error when the backend starts | Run `docker ps` to check that both containers are up. If Neo4j just started, wait about 30 seconds and try again. |
| Neo4j `Unauthorized` error | `NEO4J_PASSWORD` doesn't match the password the Neo4j data volume was created with. Changing `NEO4J_AUTH` later doesn't update an existing volume. |
| Neo4j can't create `entity_name_unique` | The existing graph has duplicate entity names. Run `MATCH (e:Entity) DETACH DELETE e` in Neo4j Browser, which deletes all entities, then restart the backend and upload your documents again. |
| `RuntimeError` about the collection dimension | The embedding model changed. See [Configuration](#configuration). |
| `Postgres is not reachable` when the backend starts | Run `docker start kg-rag-postgres`. If port 5433 is taken, map another port in `docker run` and set `POSTGRES_PORT`. |
| `Database schema is at revisions ...` | Run `alembic upgrade heads` from `backend/`. |
| A document stays at `processing` | Open `GET /api/v1/document/{doc_id}`. If no step is running and the job is `todo`, no worker is running: start the backend with `RUN_WORKER_IN_API=true`, or run `python worker.py`. A failed job waits 30 or 60 seconds before its retry. |
| Postgres `password authentication failed` | `POSTGRES_PASSWORD` doesn't match the password the Postgres data volume was created with. |
| Gemini model error | Set `GEMINI_CHAT_MODEL` in `.env` to a model that's currently available. |
| Connection error on a Streamlit page | Make sure the backend is running. If it's on another address, set `BACKEND_API_URL`. |

## Known limitations

- **PDF only, no OCR:** only `.pdf` files are accepted, and scanned PDFs won't produce usable text.
- **No authentication:** the API is open to anyone who can reach it, so run it only on your own machine.
- **Uploaded files stay on disk:** deleting a document removes it from Postgres, Qdrant and Neo4j, but not the PDF in `UPLOAD_DIR`.
- **Rate limits:** extraction makes one LLM call per chunk, up to `EXTRACTION_CONCURRENCY` at a time. If some chunks fail, the document still completes and the `extract` step shows how many failed. If every chunk fails, the job is retried.
- **Deleting during processing:** deleting a document while its upload is still being processed can leave some of its data in Qdrant or Neo4j.
- **Duplicate uploads:** uploading the same file twice creates two documents.
- **Upload size:** the limit is a fixed 50 MB. `MAX_FILE_SIZE_MB` is defined but not used.
- **Unused settings:** `MIN_RELEVANCE_SCORE`, `VECTOR_WEIGHT`, `DEFAULT_TOP_K` and `DEBUG` currently have no effect, and neither does `vector_weight` in chat requests.
