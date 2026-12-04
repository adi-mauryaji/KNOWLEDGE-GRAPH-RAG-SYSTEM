from models.document import RetrievedChunk


class PassThroughReranker:
    """Keeps the fused order. The Reranker port is where a cross-encoder goes (ADR-003, Phase 2);
    the old word-overlap bonus is gone because it outweighed RRF scores (~0.01-0.05)."""

    def rerank(self, chunks: list[RetrievedChunk], query: str) -> list[RetrievedChunk]:
        for chunk in chunks:
            chunk.final_score = chunk.score
        return sorted(chunks, key=lambda c: c.final_score, reverse=True)
