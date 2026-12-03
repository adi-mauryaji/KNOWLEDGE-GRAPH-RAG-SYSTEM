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


def test_database_url_is_built_from_the_parts(monkeypatch):
    for key in ("POSTGRES_URL", "POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_USER", "POSTGRES_DB"):
        monkeypatch.delenv(key, raising=False)
    url = make(POSTGRES_PASSWORD="p@ss/word:1").database_url
    assert (url.drivername, url.host, url.port, url.username, url.database) == (
        "postgresql+psycopg", "localhost", 5433, "kgrag", "kgrag")
    assert url.password == "p@ss/word:1"
    assert "p%40ss%2Fword%3A1" in url.render_as_string(hide_password=False)


def test_postgres_url_wins_and_gets_the_async_driver():
    url = make(POSTGRES_URL="postgresql://u:p@db.example.com:6543/app?sslmode=require",
               POSTGRES_HOST="ignored").database_url
    assert (url.drivername, url.host, url.port, url.database) == ("postgresql+psycopg", "db.example.com", 6543, "app")
    assert url.query["sslmode"] == "require"


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError):
        make(APP_PROFILE="enterprise")
