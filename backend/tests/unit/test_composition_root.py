from types import SimpleNamespace
from unittest.mock import patch

from embeddings import embedder_factory
from api.routes.documents import get_ingestion_service
from api.routes.chat import get_chat_service


class TestEmbedderFactory:

    def setup_method(self):
        embedder_factory._default_embedder.cache_clear()

    def teardown_method(self):
        embedder_factory._default_embedder.cache_clear()

    def test_default_embedder_is_built_once(self):
        """Every caller shares one embedder, so a local model loads once per process"""
        fake_settings = SimpleNamespace(EMBEDDING_PROVIDER="bge", BGE_MODEL_NAME="test-model")
        with patch.object(embedder_factory, "BGEEmbedder") as bge, \
             patch.object(embedder_factory, "get_settings", return_value=fake_settings):
            first = embedder_factory.get_embedder()
            second = embedder_factory.get_embedder()

        assert first is second
        bge.assert_called_once_with("test-model")

    def test_explicit_settings_build_a_new_embedder(self):
        fake_settings = SimpleNamespace(EMBEDDING_PROVIDER="bge", BGE_MODEL_NAME="test-model")
        with patch.object(embedder_factory, "BGEEmbedder") as bge:
            embedder_factory.get_embedder(fake_settings)
            embedder_factory.get_embedder(fake_settings)

        assert bge.call_count == 2


def test_route_dependencies_return_shared_services():
    """Routes read the services built once in main.lifespan, never build their own"""
    ingestion, chat = object(), object()
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        ingestion_service=ingestion, chat_service=chat,
    )))

    assert get_ingestion_service(request) is ingestion
    assert get_chat_service(request) is chat
