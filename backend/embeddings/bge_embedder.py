from sentence_transformers import SentenceTransformer
from .base_embedder import BaseEmbedder

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

class BGEEmbedder(BaseEmbedder):
    """ Locate krne ke liye BGE embeddings ko sentence transformers ke help se"""
    
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)
        self._dimension = self.model.get_sentence_embedding_dimension()
        print(f"💚 BGE model loaded: {model_name} (dim={self._dimension})")

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_text(self, text: str) -> list[float]:
        """Queries get BGE's retrieval instruction (BAAI model card: queries only, not passages)"""
        return self.model.encode(QUERY_INSTRUCTION + text, normalize_embeddings=True).tolist()
     
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Passages are embedded as they are"""
        embeddings  = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=len(texts) > 100
        )
        return embeddings.tolist()