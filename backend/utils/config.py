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


    # Tenancy: every request uses this tenant until auth arrives (ADR-003, Phase 3)

    DEFAULT_TENANT_ID: str = "default"


    # Job queue (ADR-006): the API process also runs the ingestion worker unless
    # this is false; then start `python worker.py` from backend/ separately

    RUN_WORKER_IN_API: bool = True


    # Chunking

    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    # "semantic" is not implemented by the chunker, so it is not accepted here
    CHUNKING_STRATEGY: Literal["recursive","sentence"]="recursive"


    # Entity Extraction

    EXTRACTION_MODEL: str = "gpt-4o-mini"
    SKIP_EXTRACTION: bool = False
    # Thinking models spend part of this budget before the JSON starts;
    # 1000 cut gemini-3.8-flash output off mid-JSON (2026-11-05 run)
    EXTRACTION_MAX_TOKENS: int = 4000
    # Parallel extraction calls per document; lower it when free-tier rate limits bite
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
                "graph": self.RRF_WEIGHT_GRAPH}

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