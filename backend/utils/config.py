from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import model_validator
from sqlalchemy.engine import URL, make_url
from functools import lru_cache
from typing import Any, Literal

# A profile changes these defaults only; any value set in .env or the
# environment wins. The field defaults below are the local-free profile (₹0).
# cloud-free comes with the hosted adapters (ADR-003, Phase 3).
PROFILE_DEFAULTS: dict[str, dict[str, Any]] = {
    "local-free": {},
    "paid": {
        "LLM_PROVIDER": "openai",
        "EMBEDDING_PROVIDER": "openai",
        "COLLECTION_NAME": "documents",
    },
}


class Settings(BaseSettings):
    model_config=SettingsConfigDict(
        env_file = ("../.env",".env"),
        env_file_encoding = "utf-8",
        case_sensitive = True,
        extra = "ignore"
    )

    APP_PROFILE: Literal["local-free", "paid"] = "local-free"


    #LLM Provider(Suplier mafiq boleto)

    LLM_PROVIDER: Literal["openai","gemini"]="gemini"
    OPENAI_API_KEY: str = ""
    # Any OpenAI-compatible API (Groq, OpenRouter, Ollama); None = OpenAI itself
    OPENAI_BASE_URL: str | None = None
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    GEMINI_API_KEY: str = ""
    GEMINI_CHAT_MODEL: str = "gemini-3.5-flash-lite"


    # Embeddings

    EMBEDDING_PROVIDER: Literal["openai","bge","gemini"]="bge"
    EMBEDDING_DIMENSION: int = 1536
    BGE_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"


    # Qdrant

    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    COLLECTION_NAME: str = "documents_bge"


    # Neo4j

    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "password"


    # PostgreSQL: the system of record (ADR-003). POSTGRES_URL, when set,
    # wins over the parts, e.g. a hosted database's connection string

    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5433
    POSTGRES_USER: str = "kgrag"
    POSTGRES_PASSWORD: str = "password"
    POSTGRES_DB: str = "kgrag"
    POSTGRES_URL: str | None = None


    # Tenancy (ADR-003, ADR-041): a request's tenant comes from its API key. With
    # AUTH_REQUIRED false a request without a key is the default tenant, which is what
    # keeps the single-user demo, the eval harness and the test suite working; a request
    # WITH a key is always resolved, and an unknown key is always 401, never a silent
    # downgrade to this tenant. Set it true before anyone but the operator can reach the API.

    DEFAULT_TENANT_ID: str = "default"
    AUTH_REQUIRED: bool = False


    # Per-tenant quotas (ADR-043): the two routes that cost real work are counted against
    # the tenant its key resolves to. OFF by default, and the reason is semantic rather than
    # convenient - with AUTH_REQUIRED false every request IS the default tenant, so an
    # enabled quota would be one global throttle on the deployment and not a budget per
    # client. Turn both on together. A limit of 0 or less switches that one window off, so
    # a daily ceiling can run without a per-minute one.
    # The numbers are shaped by what the deployment itself has to live inside: the Gemini
    # free tier is 15 requests a MINUTE and 500 a DAY (ADR-028), and one answered question
    # costs 1 generate call, so 300 a day leaves the measuring harness its room.
    QUOTA_ENABLED: bool = False
    QUOTA_CHAT_PER_MINUTE: int = 15
    QUOTA_CHAT_PER_DAY: int = 300
    QUOTA_UPLOAD_PER_MINUTE: int = 5
    QUOTA_UPLOAD_PER_DAY: int = 50
    # Closed windows are dropped by a periodic job; a minute window is 1440 rows a day per
    # tenant per bucket, so the table is a bounded cost only because this runs.
    QUOTA_RETAIN_HOURS: int = 48


    # Job queue (ADR-006): the API process also runs the ingestion worker unless
    # this is false; then start `python worker.py` from backend/ separately

    RUN_WORKER_IN_API: bool = True


    # Chunking

    # 390, not a round 512, and it is a measured value rather than a default (ADR-023).
    # Until 2026-12-10 the splitter reserved room for a metadata string this pipeline never
    # prepends, so a configured 512 really chunked at 512 - 122 = 390. Fixing that made the
    # chunks 22.8% larger and measurably worse on both golden sets: cross-document
    # recall@10 0.345 -> 0.274, hit@10 0.643 -> 0.500, and on the 30-question set
    # recall@1 0.783 -> 0.483 with mrr 0.864 -> 0.683 and ~1 s more latency. So the bug had
    # been tuning this knob, and 390 is the setting it had arrived at. Every number in
    # ADR-019, ADR-021 and ADR-022 belongs to this value. Human's call, 2026-12-10.
    CHUNK_SIZE: int = 390
    CHUNK_OVERLAP: int = 50
    # "semantic" is not implemented by the chunker, so it is not accepted here
    CHUNKING_STRATEGY: Literal["recursive","sentence"]="recursive"


    # Entity Extraction

    # Who reads the entities out of a chunk (ADR-042). "llm": one API call per chunk, which on
    # the Gemini free tier is 500 chunks a day and so ~6 days for this 4024-chunk corpus
    # (ADR-028). "gliner": a local zero-shot span model on the CPU - no quota, no money, same
    # answer every run, and no relationships at all.
    EXTRACTION_PROVIDER: Literal["llm","gliner"] = "gliner"
    EXTRACTION_MODEL: str = "gpt-4o-mini"
    SKIP_EXTRACTION: bool = False

    # GLiNER (EXTRACTION_PROVIDER=gliner). Apache-2.0 weights, 843 MB, CPU. The `-v2.5`
    # repository is the one to use and not `urchade/gliner_medium-v2.1`: v2.1 ships no
    # tokenizer, so transformers converts DeBERTa's `spm.model` at load time, and that path
    # imports `sentencepiece_model_pb2`, whose gencode (7.36.1) is newer than the protobuf
    # runtime (5.29.6) that google-ai-generativelanguage pins this venv to -> VersionError.
    # v2.5 ships `tokenizer.json`, so no conversion happens and no protobuf is touched.
    GLINER_MODEL: str = "gliner-community/gliner_medium-v2.5"
    # Span confidence floor. GLiNER's own default is 0.5; 0.35 is this corpus's, measured on
    # 25 chunks against the same chunks' Gemini extraction (ADR-042): at 0.5 two chunks in 25
    # came back with NO entity and the extractor recovered 61% of the LLM's entities, at 0.35
    # one chunk and 64%, for 1.77x the LLM's entity density and 0.1 s a chunk more.
    GLINER_THRESHOLD: float = 0.35
    # Words per forward pass, counted the way GLiNER counts them (a word, or one character
    # of punctuation), against the model's `max_len` of 384. 340 leaves room for the five
    # label words and the span markers the model prepends. Measured, not guessed: at 280
    # *whitespace* words a court-opinion chunk reached the model as 406 of ITS words and the
    # tail was truncated - silently, as a `UserWarning` the worker would never show.
    GLINER_MAX_WORDS: int = 340
    # Words two windows share, so an entity on the boundary is still seen whole
    GLINER_WINDOW_OVERLAP: int = 24
    # Entities kept per chunk, best score first; 0 = no cap. A cap is what keeps one dense
    # chunk from dominating the graph's MENTIONS and with it the graph retriever's scores
    GLINER_MAX_ENTITIES_PER_CHUNK: int = 20
    # CPU threads for the forward pass; 0 = torch's own default (physical cores)
    GLINER_THREADS: int = 0
    # Thinking models spend part of this budget before the JSON starts;
    # 1000 cut gemini-3.8-flash output off mid-JSON (2026-11-05 run)
    EXTRACTION_MAX_TOKENS: int = 4000
    # Parallel extraction calls per document; lower it when free-tier rate limits bite
    # One log line per query stage (dense, keyword, graph, citation, rerank, llm, cite-check)
    # with its duration, grouped by a trace id: ADR-003's tracing, on stdlib logging. The
    # end-to-end figure was the only latency anyone had, and 6.4 s a question does not say
    # which stage spent it. ~7 lines a query, so it stays on while the project is being tuned.
    TRACING: bool = True
    EXTRACTION_CONCURRENCY: int = 5
    # Requests per minute the extractor allows itself, 0 = no client-side limit.
    # The Gemini free tier gives 15/min for gemini-3.5-flash-lite; above it the API
    # returns 429 and those chunks reach the graph with no entities
    # (7 of 25 chunks lost that way on 20120008178.pdf, 2026-12-05).
    EXTRACTION_RPM: int = 15
    # Extra attempts after a 429, honouring the delay Google asks for
    EXTRACTION_RETRIES: int = 3
    # Longest single wait between those attempts, in seconds
    EXTRACTION_RETRY_MAX_WAIT: float = 70.0
    # Skip entity extraction on bibliography chunks. An entity retriever matches question
    # words against entity names, so a reference list is the worst input it can get: 102 of
    # 1910.01719v1.pdf's 183 chunks are its bibliography and produced most of that
    # document's 3132 entities as author names (ADR-013 amendment 2, L-016). Skipped chunks
    # stay in Qdrant and stay findable by dense and BM25 search.
    EXTRACTION_SKIP_REFERENCES: bool = True
    # Citation-entry markers ("vol.", "pp.", "doi:", "[Online]", ...) a chunk needs before it
    # counts as a reference list; 0 disables the filter even when the flag above is on
    EXTRACTION_REFERENCE_MARKERS: int = 3


    # Retrieval

    # Token ceiling on the context, estimated at 4 characters a token. It was hardcoded at
    # 4000 where no setting could reach it, and it BINDS - but it has never cost an expected
    # passage. Measured deterministically at top_k=10 by `evaluation/context_run.py`
    # (2026-12-10, both golden sets, no LLM call): on the 30-question set it truncates 12 of
    # 30 questions, each losing exactly ONE trailing chunk, and 4395 tokens would remove the
    # ceiling entirely; on the cross-document set nothing truncates at all. In both sets
    # `expectations in prompt` is IDENTICAL at 4000 and 16000, so no recorded `in context`
    # figure depends on this value. 4000 stays the default from the five-arm A/B (ADR-027).
    MAX_CONTEXT_TOKENS: int = 4000
    DEFAULT_TOP_K: int = 5
    MIN_RELEVANCE_SCORE: float = 0.5
    # Reciprocal rank fusion of dense, BM25 and graph results: score = sum w / (RRF_K + rank)
    RRF_K: int = 60
    # Weight per fused list; 1.0 is plain RRF and 0 leaves a list out.
    # The graph list ranks badly on its own (recall@1 0.18), and at equal weight its agreement
    # reached rank 1: on the golden set, weight 1.0 scored recall@1 0.24 / mrr@10 0.42 against
    # 0.68 / 0.78 at 0.1, while recall@3 stayed above the no-graph number. Hence 0.1 (ADR-013).
    # Re-measure when the corpus grows: `python -m evaluation.run --graph-weight 1,0.25,0.1,0`.
    RRF_WEIGHT_VECTOR: float = 1.0
    RRF_WEIGHT_KEYWORD: float = 1.0
    RRF_WEIGHT_GRAPH: float = 0.1
    # The citation list (ADR-017): chunks from documents the dense hits' documents cite, are
    # cited by, or co-cite. It starts at 1.0 rather than the graph list's 0.1 because it is
    # ground truth, not inference - an arXiv id in a reference list either is there or is not -
    # and because it exists precisely to surface passages the other lists never reach. Measure
    # Measured on the 13 cross-document questions (`--citation-weight 1,0.5,0.25,0.1`): every
    # weight buys the same one connection (conn@10 0.08 against fusion's 0.00) and the same
    # recall@10 0.18 against 0.14, but 1.0 costs the most at the top - recall@1 0.00 / mrr 0.07
    # against fusion's 0.07 / 0.17, where 0.1-0.25 hold 0.04 / 0.12-0.13. So NOT 1.0, and 0.25
    # provisionally; the final value is the human's, as RRF_WEIGHT_GRAPH was (ADR-013). n=13,
    # where one question is worth 0.08, so this is directional.
    RRF_WEIGHT_CITATION: float = 0.25
    CITATION_EXPANSION: bool = True
    # How many of the dense list's documents to hop from, and how many to hop to. Small on
    # purpose: the expansion runs a second dense pass scoped to the documents it reaches, so a
    # wide hop would dilute that pass back towards an unscoped search.
    CITATION_SEED_DOCUMENTS: int = 3
    CITATION_EXPAND_DOCUMENTS: int = 5
    # How many resolved citations to follow from a seed. 1 is the measured default and stays
    # so until a golden set rewards more: on the live 44-document corpus a second hop adds 81
    # document pairs to the 91 at one hop (+89% reach, measured 2026-12-10), but the corpus
    # golden set's cross-document questions were BUILT from one-hop pairs, so it cannot reward
    # the second hop - only dilute the expansion's budget. Raise it with a measurement.
    CITATION_MAX_HOPS: int = 1
    # No floor on the expansion's own dense pass: these are the passages that did NOT clear
    # MIN_RELEVANCE_SCORE globally, which is the whole reason this retriever exists.
    CITATION_MIN_SCORE: float = 0.0
    # Chunks kept per reached document, round-robin, so every document the hop reached sits
    # inside the first few ranks. Measured on the 13 cross-document questions at citation
    # weight 0.25: 2 scored recall@10 0.14 / conn@10 0.00, and 5 scored 0.18 / 0.08 - the same
    # as 10, 20 and unlimited, so 5 is the knee. Coverage and depth are both needed and pull
    # against each other: with 2, hipporag2.pdf surfaced but the passage x12 needed from
    # ms-graphrag.pdf was cut, and with plain relevance order and no cap the opposite happened.
    CITATION_CHUNKS_PER_DOCUMENT: int = 5
    # Whether the scoped pass is dense + BM25 fused rather than dense alone. The hop reaches a
    # document holding an expected passage in 7 of the 13 cross-document questions and scoped
    # DENSE then surfaces it in 1; scoped BM25 surfaces 2 and the fusion of the two surfaces 3
    # (x01's passage moves rank 9 -> 1, and x12's and x13's appear at all). BM25 costs ~5 ms.
    # Measured, and stated plainly: it improves the COMPONENT and no system metric - the fused
    # and reranked rows read the same with it on and off, at every reranker window tested,
    # because at weight 0.25 this list's unique chunks never reach the window at all (ADR-021).
    # ON since 2026-12-09 by the human's decision, on that component-quality ground alone.
    CITATION_SCOPED_KEYWORD: bool = True

    # Reranker (ADR-019; human chose cross-encoder 2026-12-08 at top_n 20, raised to 40 on
    # 2026-12-09 by ADR-021 - the reasons are under `RERANKER_TOP_N`). `passthrough`
    # keeps fusion's order; `cross-encoder` re-scores each (query, passage) pair with a model
    # that reads both together, which is why it ranks better and why it cannot be used for
    # search - it runs on every candidate it is given.
    #
    # Measured, cross-document golden set, fused+cite(0.25) -> +rerank: recall@10 0.18 -> 0.29
    # at top_n 20 (0.35 unbounded), hit@10 0.29 -> 0.43, conn@10 0.08 -> 0.15; old 30-question
    # set: recall@1 0.55 -> 0.75, mrr 0.71 -> 0.83. conn@10 missed the 0.23 fixed before the
    # run, and ADR-019 records why that gate was the wrong one rather than reading it as a
    # failure of the model.
    #
    # top_n bounds the cost, which is linear in candidates. On this laptop (Ryzen 5 5500U, no
    # GPU) real chunks cost ~60 ms a pair: 20 -> ~1.3 s a query, 40 -> ~2.6 s, unbounded (~127
    # fused candidates) -> ~7 s, against ~5 ms for fusion alone. A bounded rerank only reorders
    # - the tail it never reads keeps fusion's order below the scored ones.
    #
    # 40 since 2026-12-09, and ADR-021 is why the earlier 20 was wrong. A reranker can only
    # reorder what it READS, and at 20 it reads 9 of the 17 expected passages the candidate
    # pool holds; at 40 it reads 15, and at 60 all 17. Measured at 40: cross-document
    # recall@10 0.29 -> 0.35, hit@10 0.43 -> 0.64, mrr 0.17 -> 0.20, and the 30-question set
    # better on every measure (recall@1 0.75 -> 0.78, recall@10 0.88 -> 0.92). conn@10 reads
    # 0.08 against 20's 0.15, which is ONE question on n=13 and is the metric ADR-019 itself
    # recorded as mis-specified for a ranking change. 60 is identical to 40 at 3.9 s, so 40 is
    # the knee - and the reason is measured rather than coincidental: the 2 passages past
    # fused depth 40 are never ranked into the top 10 anyway. Nothing above 40 is worth paying
    # for, and above 40 the ceiling is the MODEL - it scores 17 of the 28 expected passages
    # BELOW the weakest chunk already holding a top-10 slot, at -7 to -11 logits (ADR-021).
    #
    # Cold start: the model is ~90 MB and loads on first use - ~45 s the first time, including
    # the download, and ~3 s afterwards from the Hugging Face cache - so the first query after
    # a restart pays for it. Warming it at startup is a Phase 3 item.
    RERANKER: str = "cross-encoder"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_TOP_N: int | None = 40
    RERANKER_BATCH_SIZE: int = 16
    # Tokens a (query, passage) pair is truncated to. The cost of the stage is roughly
    # linear in it - measured 2026-12-12 on 40 real candidates: 512 -> 2368 ms a query,
    # 384 -> 2286 ms, 256 -> 1333 ms - but it is a QUALITY knob, not a free one, because
    # a truncated passage is scored on less of itself. 512 is the model's own maximum.
    RERANKER_MAX_LENGTH: int = 512


    # Upload

    # Root of the local blob store: files are kept as <tenant>/<doc_id>.pdf
    UPLOAD_DIR: str = "/app/uploads"
    MAX_FILE_SIZE_MB: int = 50


    # App

    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"


    @property
    def rrf_weights(self) -> dict[str, float]:
        """The weight per fused list, keyed by the retriever names HybridRetriever fuses under."""
        return {"vector": self.RRF_WEIGHT_VECTOR, "keyword": self.RRF_WEIGHT_KEYWORD,
                "graph": self.RRF_WEIGHT_GRAPH, "citation": self.RRF_WEIGHT_CITATION}

    @property
    def database_url(self) -> URL:
        if self.POSTGRES_URL:
            return make_url(self.POSTGRES_URL).set(drivername="postgresql+psycopg")
        return URL.create(
            "postgresql+psycopg",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD,
            host=self.POSTGRES_HOST,
            port=self.POSTGRES_PORT,
            database=self.POSTGRES_DB,
        )


    @model_validator(mode="before")
    @classmethod
    def _apply_profile(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for key, value in PROFILE_DEFAULTS.get(data.get("APP_PROFILE", "local-free"), {}).items():
                data.setdefault(key, value)
        return data


    def get_embedding_dimension(self) -> int:
        dimensions = {
            "openai": {
                "text-embedding-3-small": 1536,
                "text-embedding-3-large": 3072,
                "text-embedding-ada-002": 1536,
            },
            "bge": {
                "BAAI/bge-small-en-v1.5": 384,  
                "BAAI/bge-base-en-v1.5": 768,
                "BAAI/bge-large-en-v1.5": 1024,
            },
            "gemini": {
                "models/embedding-001": 768,
                "models/text-embedding-004": 768,
            }
        }
        provider_dims=dimensions.get(self.EMBEDDING_PROVIDER,{})
        model_key = (
            self.OPENAI_EMBEDDING_MODEL if self.EMBEDDING_PROVIDER=="openai"
            else self.BGE_MODEL_NAME if self.EMBEDDING_PROVIDER=="bge"
            else "models/embedding-001"
        )
        return provider_dims.get(model_key,self.EMBEDDING_DIMENSION)

@lru_cache
def get_settings() -> Settings:
    return Settings()