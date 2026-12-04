from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client import models
from qdrant_client.models import Distance, VectorParams

from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


@lru_cache
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)


# Payload indexes: tenant (stored together per tenant), document filter, and BM25 on the chunk text
PAYLOAD_INDEXES = {
    "tenant_id": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
    "doc_id": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
    "text": models.TextIndexParams(
        type=models.TextIndexType.TEXT,
        tokenizer=models.TokenizerType.WORD,
        lowercase=True,
        stopwords=models.Language.ENGLISH,
        stemmer=models.SnowballParams(type=models.Snowball.SNOWBALL, language=models.SnowballLanguage.ENGLISH),
        scoring=models.TextScoringParams(type=models.TextScoringType.BM25),
    ),
}


def ensure_payload_indexes(client: QdrantClient, collection: str) -> None:
    existing = client.get_collection(collection).payload_schema or {}
    for field, schema in PAYLOAD_INDEXES.items():
        if field not in existing:
            client.create_payload_index(collection, field_name=field, field_schema=schema, wait=True)
            logger.info(f"Created Qdrant payload index on {field}")


async def init_qdrant() -> None:
    client = get_qdrant_client()
    size = settings.get_embedding_dimension()

    if client.collection_exists(settings.COLLECTION_NAME):
        existing = client.get_collection(settings.COLLECTION_NAME).config.params.vectors.size
        if existing != size:
            raise RuntimeError(
                f"Collection '{settings.COLLECTION_NAME}' ka dimension {existing} hai, "
                f"par current embedding model {size} deta hai. "
                "Collection delete karke documents dobara upload karo."
            )
        ensure_payload_indexes(client, settings.COLLECTION_NAME)
        return

    client.create_collection(
        collection_name=settings.COLLECTION_NAME,
        vectors_config=VectorParams(size=size, distance=Distance.COSINE),
    )
    logger.info(f"Created Qdrant collection: {settings.COLLECTION_NAME} (dim={size})")
    ensure_payload_indexes(client, settings.COLLECTION_NAME)
