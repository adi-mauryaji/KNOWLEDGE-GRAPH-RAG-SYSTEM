from functools import lru_cache

from .base_embedder import BaseEmbedder
from .openai_embedder import OpenAIEmbedder
from .bge_embedder import BGEEmbedder
from .gemini_embedder import GeminiEmbedder
from utils.config import get_settings, Settings

def get_embedder(settings: Settings = None) -> BaseEmbedder:
    """ Factory - choose embedder from config.
    Without explicit settings, every caller shares one instance per process,
    so a local model (BGE) loads once instead of on every request."""
    if settings is None:
        return _default_embedder()
    return _build_embedder(settings)


@lru_cache(maxsize=1)
def _default_embedder() -> BaseEmbedder:
    return _build_embedder(get_settings())


def _build_embedder(settings: Settings) -> BaseEmbedder:
    providers = {
        "openai": lambda: OpenAIEmbedder(settings.OPENAI_EMBEDDING_MODEL),
        "bge": lambda: BGEEmbedder(settings.BGE_MODEL_NAME),
        "gemini": lambda: GeminiEmbedder(),
    }

    provider = settings.EMBEDDING_PROVIDER.lower()
    if provider not in providers:
        raise ValueError(f"Unknown embedding provider: {provider}")

    return providers[provider]()
