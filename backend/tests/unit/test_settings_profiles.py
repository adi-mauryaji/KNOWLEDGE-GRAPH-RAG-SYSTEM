import pytest

from utils.config import Settings

PROFILE_KEYS = ["APP_PROFILE", "LLM_PROVIDER", "EMBEDDING_PROVIDER", "COLLECTION_NAME"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in PROFILE_KEYS:
        monkeypatch.delenv(key, raising=False)


def make(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_default_profile_is_local_free():
    s = make()
    assert s.APP_PROFILE == "local-free"
    assert (s.LLM_PROVIDER, s.EMBEDDING_PROVIDER, s.COLLECTION_NAME) == ("gemini", "bge", "documents_bge")
    assert s.get_embedding_dimension() == 384


def test_paid_profile_switches_providers():
    s = make(APP_PROFILE="paid")
    assert (s.LLM_PROVIDER, s.EMBEDDING_PROVIDER, s.COLLECTION_NAME) == ("openai", "openai", "documents")
    assert s.get_embedding_dimension() == 1536


def test_explicit_value_beats_the_profile():
    s = make(APP_PROFILE="paid", LLM_PROVIDER="gemini")
    assert s.LLM_PROVIDER == "gemini"
    assert s.EMBEDDING_PROVIDER == "openai"


def test_environment_beats_the_profile(monkeypatch):
    monkeypatch.setenv("APP_PROFILE", "paid")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "bge")
    s = Settings(_env_file=None)
    assert (s.LLM_PROVIDER, s.EMBEDDING_PROVIDER) == ("openai", "bge")


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError):
        make(APP_PROFILE="enterprise")
