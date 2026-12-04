from typing import Literal

from qdrant_client import QdrantClient, models
from core.ports import Embedder
from models.document import RetrievedChunk


def _filter(tenant_id: str, doc_ids: list[str] | None) -> models.Filter:
    """Every query is scoped to one tenant; doc_ids, when given, narrows it further"""
    must: list = [models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))]
    if doc_ids:
        must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids)))
    return models.Filter(must=must)


def _to_chunk(point, source: Literal["vector", "keyword", "graph"], score: float | None = None) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        chunk_id=str(point.id), text=payload.get("text", ""), doc_id=payload.get("doc_id", ""),
        filename=payload.get("filename", ""), page_number=payload.get("page_number", 0),
        score=point.score if score is None else score, source=source,
    )


class VectorRetriever:
    """Qdrant adapter for the VectorIndex port: dense vectors + BM25 on the `text` payload"""

    def __init__(self, client: QdrantClient, embedder: Embedder, collection: str):
        self.client = client
        self.embedder = embedder
        self.collection = collection

    def search(self, query: str, top_k: int, doc_ids: list[str] | None, tenant_id: str,
               min_score: float = 0.5) -> list[RetrievedChunk]:
        """Dense: embed the query, nearest chunks above min_score"""
        result = self.client.query_points(
            collection_name=self.collection,
            query=self.embedder.embed_text(query),
            query_filter=_filter(tenant_id, doc_ids),
            limit=top_k,
            score_threshold=min_score,
            with_payload=True,
        )
        return [_to_chunk(p, "vector") for p in result.points]

    def keyword_search(self, query: str, top_k: int, doc_ids: list[str] | None,
                       tenant_id: str) -> list[RetrievedChunk]:
        """BM25 over the full-text index on `text` (Qdrant >= 1.20)"""
        result = self.client.query_points(
            collection_name=self.collection,
            query=models.TextQuery(text=query),
            using="text",
            query_filter=_filter(tenant_id, doc_ids),
            limit=top_k,
            with_payload=True,
        )
        return [_to_chunk(p, "keyword") for p in result.points]

    def fetch_by_ids(self, chunk_ids: list[str]) -> list[RetrievedChunk]:
        """Chunk text for ids found by the graph"""
        if not chunk_ids:
            return []
        points = self.client.retrieve(collection_name=self.collection, ids=chunk_ids, with_payload=True)
        return [_to_chunk(p, "graph", score=1.0) for p in points]

    def upsert_chunks(self, chunks: list[dict], tenant_id: str) -> None:
        """Store embeddings + metadata in Qdrant"""
        embeddings = self.embedder.embed_batch([c["text"] for c in chunks])
        points = [
            models.PointStruct(
                id=chunk["chunk_id"],
                vector=emb,
                payload={
                    "text": chunk["text"],
                    "doc_id": chunk["doc_id"],
                    "tenant_id": tenant_id,
                    "filename": chunk["filename"],
                    "page_number": chunk.get("page_number", 0),
                    "chunk_index": chunk.get("chunk_index", i),
                },
            )
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
        ]
        for i in range(0, len(points), 100):
            self.client.upsert(collection_name=self.collection, points=points[i:i + 100], wait=True)

    def delete_document(self, doc_id: str) -> None:
        """Remove every chunk of one document"""
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]),
        )
