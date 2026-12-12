"""The Extractor port's adapter, chosen by settings (ADR-042).

Same shape as `bootstrap.build_reranker`: an unknown name fails loudly instead of quietly
falling back, because a silent fallback here reads downstream as "this corpus has no
entities", which is exactly the state ADR-042 exists to end.
"""
from __future__ import annotations

from core.ports import Extractor
from graph.entity_extractor import EntityExtractor
from graph.gliner_extractor import GLiNERExtractor
from utils.config import Settings, get_settings


def get_extractor(settings: Settings | None = None) -> Extractor:
    settings = settings or get_settings()
    provider = settings.EXTRACTION_PROVIDER.lower()
    if provider == "llm":
        return EntityExtractor()
    if provider == "gliner":
        # Spelled out rather than letting the adapter read the settings itself, so the
        # composition root is the only place that knows where a value came from.
        return GLiNERExtractor(model_name=settings.GLINER_MODEL,
                               threshold=settings.GLINER_THRESHOLD,
                               max_words=settings.GLINER_MAX_WORDS,
                               overlap=settings.GLINER_WINDOW_OVERLAP,
                               max_entities=settings.GLINER_MAX_ENTITIES_PER_CHUNK,
                               threads=settings.GLINER_THREADS)
    raise ValueError(f"unknown EXTRACTION_PROVIDER {settings.EXTRACTION_PROVIDER!r}: llm | gliner")
