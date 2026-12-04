"""VectorIndex adapter on a real Qdrant (>= 1.20): a throwaway collection with the app's
payload indexes, tiny fake vectors. Skipped when Qdrant is not reachable."""
import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from core.ids import uuid7
from vector_store.qdrant_client import ensure_payload_indexes
from vector_store.vector_retriever import VectorRetriever


class AxisEmbedder:
    """2-d vectors: text about databases points one way, everything else the other"""
    dimension = 2

    def _vec(self, text):
        return [1.0, 0.0] if "database" in text.lower() else [0.0, 1.0]

    def embed_text(self, text):
        return self._vec(text)

    def embed_batch(self, texts):
        return [self._vec(t) for t in texts]


@pytest.fixture
def index():
    from utils.config import get_settings
    settings = get_settings()
    client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT, timeout=5)
    try:
        client.get_collections()
    except Exception as e:
        pytest.skip(f"Qdrant not reachable: {e}")
    name = f"test_{uuid.uuid4().hex}"
    client.create_collection(name, vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    ensure_payload_indexes(client, name)
    yield VectorRetriever(client, AxisEmbedder(), name)
    client.delete_collection(name)


def chunk(doc_id, text, i=0):
    return {"chunk_id": str(uuid7()), "doc_id": doc_id, "text": text, "filename": "f.pdf",
            "page_number": 1, "chunk_index": i}


@pytest.mark.integration
def test_dense_keyword_tenant_and_document_scoping(index):
    doc_a, doc_b, doc_other = str(uuid7()), str(uuid7()), str(uuid7())
    qdrant = chunk(doc_a, "Qdrant is a vector database written in Rust.")
    neo4j = chunk(doc_a, "Neo4j is a graph database developed by Neo4j Inc.", 1)
    bert = chunk(doc_b, "BERT is a language model created by Google.")
    foreign = chunk(doc_other, "Qdrant is also mentioned by another tenant.")
    index.upsert_chunks([qdrant, neo4j], "t1")
    index.upsert_chunks([bert], "t1")
    index.upsert_chunks([foreign], "t2")

    dense = index.search("which database", 10, None, "t1", min_score=0.5)
    assert {c.chunk_id for c in dense} == {qdrant["chunk_id"], neo4j["chunk_id"]}
    assert all(c.source == "vector" for c in dense)

    # BM25 with English stemming: "creates" matches "created"; ranked by term statistics
    keyword = index.keyword_search("who creates language models", 10, None, "t1")
    assert [c.chunk_id for c in keyword] == [bert["chunk_id"]]
    assert keyword[0].source == "keyword" and keyword[0].score > 0

    assert [c.chunk_id for c in index.keyword_search("qdrant", 10, None, "t1")] == [qdrant["chunk_id"]]
    assert [c.chunk_id for c in index.keyword_search("qdrant", 10, None, "t2")] == [foreign["chunk_id"]]
    assert index.keyword_search("qdrant", 10, [doc_b], "t1") == []

    fetched = index.fetch_by_ids([bert["chunk_id"]])
    assert [(c.chunk_id, c.text, c.source) for c in fetched] == [(bert["chunk_id"], bert["text"], "graph")]

    index.delete_document(doc_a)
    assert index.keyword_search("database", 10, None, "t1") == []
