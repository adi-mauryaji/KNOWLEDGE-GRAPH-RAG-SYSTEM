"""Per-tenant quotas (ADR-043): the window arithmetic, and the HTTP seam that spends it.

ADR-041 made a request's tenant its API key. These tests are about what that key is now
worth per minute and per day, and three of them exist because the opposite behaviour would
be invisible in production:

- the budget belongs to the TENANT, so minting a second key must not buy a second budget;
- the reads are NOT charged, so a UI listing documents cannot exhaust the budget that
  protects answering;
- the counter failing must serve the request, not refuse it - a quota is a fairness device
  and must never be the reason a deployment is down.
"""
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from api import quotas, tenancy
from core.quota import DAY, MINUTE, budgets_for, retry_after, window_start
from fakes import FakeJobQueue, InMemoryApiKeyStore, InMemoryDocumentRepository, InMemoryUsageStore
from main import app
from services.chat_service import ChatService
from test_ports import FakeLLM, FakeRetriever, make_ingestion
from utils.config import Settings

NOW = datetime(2026, 12, 13, 10, 30, 45, tzinfo=timezone.utc)


def make_settings(**values) -> Settings:
    """Settings that ignore the repo's .env, so a developer's own QUOTA_* cannot decide
    what these tests assert. The dict unpack keeps `_env_file` out of pyright's way,
    as in test_auth.py."""
    return Settings(**{"_env_file": None, "QUOTA_ENABLED": True, **values})


# --- the arithmetic, with no storage and no HTTP ------------------------------------------

def test_a_window_is_truncated_from_the_epoch_in_utc():
    assert window_start(NOW, MINUTE) == datetime(2026, 12, 13, 10, 30, tzinfo=timezone.utc)
    assert window_start(NOW, DAY) == datetime(2026, 12, 13, 0, 0, tzinfo=timezone.utc)


def test_a_window_start_is_the_same_whatever_the_callers_timezone():
    """Two processes must agree on the boundary without sharing a clock origin."""
    elsewhere = NOW.astimezone(timezone(timedelta(hours=5, minutes=30)))
    assert window_start(elsewhere, MINUTE) == window_start(NOW, MINUTE)
    assert window_start(elsewhere, DAY) == window_start(NOW, DAY)


def test_retry_after_is_never_zero():
    """`Retry-After: 0` invites a hot loop from a client that honours it."""
    last_moment = datetime(2026, 12, 13, 10, 30, 59, 999999, tzinfo=timezone.utc)
    assert retry_after(last_moment, MINUTE) == 1
    assert retry_after(NOW, MINUTE) == 15


def test_a_non_positive_limit_switches_one_window_off_not_everything():
    assert [b.window_seconds for b in budgets_for("chat", 15, 300)] == [MINUTE, DAY]
    assert [b.window_seconds for b in budgets_for("chat", 0, 300)] == [DAY]
    assert [b.window_seconds for b in budgets_for("chat", 15, -1)] == [MINUTE]
    assert budgets_for("chat", 0, 0) == []


def test_an_unknown_bucket_raises_rather_than_going_uncounted():
    with pytest.raises(ValueError, match="unknown quota bucket"):
        quotas.budgets("nope", make_settings())


# --- the HTTP seam ------------------------------------------------------------------------

@pytest.fixture
def api(tmp_path, monkeypatch):
    """The real app and routes, fake services, and a settings object the test owns."""
    def build(**values):
        settings = make_settings(**values)
        monkeypatch.setattr(quotas, "get_settings", lambda: settings)
        monkeypatch.setattr(tenancy, "get_settings", lambda: settings)
        usage, keys = InMemoryUsageStore(), InMemoryApiKeyStore()
        app.state.usage = usage
        app.state.api_keys = keys
        app.state.chat_service = ChatService(FakeRetriever([]), FakeLLM("an answer"))
        app.state.ingestion_service = make_ingestion(
            tmp_path, repository=InMemoryDocumentRepository(), jobs=FakeJobQueue())
        return TestClient(app), usage, keys, settings
    yield build
    for attribute in ("usage", "api_keys", "chat_service", "ingestion_service"):
        if hasattr(app.state, attribute):
            delattr(app.state, attribute)


def ask(client, headers=None):
    return client.post("/api/v1/chat", json={"query": "q"}, headers=headers or {})


def send(client, headers=None):
    return client.post("/api/v1/upload", files={"file": ("a.pdf", b"%PDF", "application/pdf")},
                       headers=headers or {})


def test_inside_the_budget_the_request_is_answered_and_counted(api):
    client, usage, _, _ = api(QUOTA_CHAT_PER_MINUTE=3)

    assert [ask(client).status_code for _ in range(3)] == [200, 200, 200]
    assert [c[1] for c in usage.calls] == ["chat"] * 6  # 3 requests x (minute, day)


def test_over_the_budget_is_429_with_a_retry_after_a_client_can_use(api):
    client, _, _, _ = api(QUOTA_CHAT_PER_MINUTE=2)

    assert [ask(client).status_code for _ in range(2)] == [200, 200]
    refused = ask(client)

    assert refused.status_code == 429
    assert refused.json()["detail"].startswith("quota exceeded: 2 chat requests a minute")
    assert 1 <= int(refused.headers["Retry-After"]) <= MINUTE


def test_the_daily_budget_is_enforced_on_its_own(api):
    """A deployment may want a day ceiling and no per-minute pacing at all."""
    client, _, _, _ = api(QUOTA_CHAT_PER_MINUTE=0, QUOTA_CHAT_PER_DAY=2)

    assert [ask(client).status_code for _ in range(2)] == [200, 200]
    refused = ask(client)

    assert refused.status_code == 429
    assert "a day" in refused.json()["detail"]
    assert int(refused.headers["Retry-After"]) > MINUTE  # the day's reset, not the minute's


def test_chat_and_upload_have_separate_budgets(api):
    """They cost unrelated things - an LLM call and a pipeline - so one must not starve the other."""
    client, _, _, _ = api(QUOTA_CHAT_PER_MINUTE=1, QUOTA_UPLOAD_PER_MINUTE=1)

    assert ask(client).status_code == 200
    assert ask(client).status_code == 429
    assert send(client).status_code == 202  # the upload budget is untouched


def test_the_reads_are_not_charged(api):
    """Listing documents must never be able to exhaust the budget that protects answering."""
    client, usage, _, _ = api(QUOTA_CHAT_PER_MINUTE=1)

    for _ in range(5):
        assert client.get("/api/v1/documents").status_code == 200

    assert usage.calls == []
    assert ask(client).status_code == 200


@pytest.mark.asyncio
async def test_two_tenants_do_not_share_a_budget(api):
    client, _, keys, _ = api(QUOTA_CHAT_PER_MINUTE=1)
    mine = {"Authorization": f"Bearer {await keys.create('alpha')}"}
    theirs = {"Authorization": f"Bearer {await keys.create('beta')}"}

    assert ask(client, mine).status_code == 200
    assert ask(client, mine).status_code == 429
    assert ask(client, theirs).status_code == 200  # beta's own budget is intact


@pytest.mark.asyncio
async def test_two_keys_of_one_tenant_share_its_budget(api):
    """The decision this records: a client that wanted more by minting a second key does
    not get it. The budget belongs to whoever the corpus belongs to."""
    client, _, keys, _ = api(QUOTA_CHAT_PER_MINUTE=1)
    first = {"Authorization": f"Bearer {await keys.create('alpha')}"}
    second = {"Authorization": f"Bearer {await keys.create('alpha')}"}

    assert ask(client, first).status_code == 200
    assert ask(client, second).status_code == 429


def test_a_counter_outage_serves_the_request_rather_than_refusing_it(api):
    """The asymmetry with auth, which fails CLOSED: a quota must never be the reason a
    deployment is down. If this ever flips, a Postgres hiccup takes the API with it."""
    client, usage, _, _ = api(QUOTA_CHAT_PER_MINUTE=1)
    usage.fail = True

    assert ask(client).status_code == 200
    assert ask(client).status_code == 200


def test_quotas_off_never_touches_the_store(api):
    """The shipped default. The demo, the harness and the suite must stay uncounted."""
    client, usage, _, _ = api(QUOTA_ENABLED=False, QUOTA_CHAT_PER_MINUTE=1)

    assert [ask(client).status_code for _ in range(4)] == [200] * 4
    assert usage.calls == []


def test_enabled_with_no_store_wired_serves_rather_than_refusing(api):
    """A half-built deployment is an availability bug, not a reason to 429 everybody."""
    client, _, _, _ = api(QUOTA_CHAT_PER_MINUTE=1)
    del app.state.usage

    assert ask(client).status_code == 200


def test_a_refused_request_still_spent_its_slot(api):
    """Documented, not accidental: it costs one atomic statement instead of a lock, and
    hammering a closed door resets nothing."""
    client, usage, _, _ = api(QUOTA_CHAT_PER_MINUTE=1)

    ask(client)
    ask(client)  # 429
    minute_counts = [v for k, v in usage.counts.items() if k[2] == MINUTE]

    assert minute_counts == [2]


def test_a_rejected_body_is_charged_because_the_quota_runs_before_validation(api):
    """Same ordering as auth, which 401s a malformed body before it is parsed. Stated here
    so a future reader finds it asserted rather than discovering it in production."""
    client, usage, _, _ = api(QUOTA_CHAT_PER_MINUTE=5)

    assert client.post("/api/v1/chat", json={"query": "   "}).status_code == 400
    assert [c[1] for c in usage.calls] == ["chat", "chat"]


# --- pruning -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_pruning_drops_closed_windows_and_keeps_open_ones():
    usage = InMemoryUsageStore()
    old = window_start(NOW - timedelta(days=3), MINUTE)
    recent = window_start(NOW, MINUTE)
    await usage.increment("alpha", "chat", MINUTE, old)
    await usage.increment("alpha", "chat", MINUTE, recent)

    dropped = await usage.prune(quotas.prune_before(NOW, make_settings(QUOTA_RETAIN_HOURS=48)))

    assert dropped == 1
    assert [k[3] for k in usage.counts] == [recent]
