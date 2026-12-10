"""The shared 429 handling: how long to wait, what counts as a 429, and the async retry loop.

Written after a 30-question answer-level run died at question 7 on a real `ResourceExhausted`:
`evaluation/answer_run.py` paced the judge's two calls a question but not the answer's, so the
true rate was half again the ceiling, and nothing retried the refusal when it came.
"""
import asyncio

import pytest

from core.llm_retry import acall_with_retry, is_rate_limit, retry_after
from core.rate_limiter import RateLimiter


# The message google.api_core raises, verbatim from the run that failed (shortened).
GOOGLE_429 = (
    "429 You exceeded your current quota, please check your plan and billing details. "
    "Please retry in 15.480183861s. [links { description: \"Learn more\" } "
    ", retry_delay { seconds: 15 } ]"
)
# What the OpenAI-compatible client hands back for the same quota, as JSON in the body.
OPENAI_429 = '{"error": {"code": 429, "details": [{"retryDelay": "57s"}]}}'


class _Named(Exception):
    """An exception whose class name is what a provider's SDK would call it."""


class ResourceExhausted(_Named):
    pass


class RateLimitError(_Named):
    pass


class Boom(Exception):
    pass


class TestRetryAfter:
    def test_takes_the_seconds_google_asks_for_in_prose(self):
        assert retry_after(ResourceExhausted(GOOGLE_429), attempt=1, max_wait=70.0) == 15.480183861

    def test_reads_the_protobuf_retry_delay_block(self):
        only_proto = ResourceExhausted("429 quota. retry_delay { seconds: 42 }")
        assert retry_after(only_proto, attempt=1, max_wait=70.0) == 42.0

    def test_reads_the_json_retry_delay_of_the_openai_client(self):
        assert retry_after(RateLimitError(OPENAI_429), attempt=1, max_wait=70.0) == 57.0

    def test_a_retry_after_header_counts_too(self):
        class _Response:
            headers = {"retry-after": "30"}

        error = RateLimitError("429 Too Many Requests")
        error.response = _Response()                                    # type: ignore[attr-defined]
        assert retry_after(error, attempt=1, max_wait=70.0) == 30.0

    def test_the_longest_wait_asked_for_wins(self):
        """Google states the same delay twice, rounded down in one of them: obey the longer."""
        assert retry_after(ResourceExhausted(GOOGLE_429), attempt=1, max_wait=70.0) > 15.0

    def test_capped_at_max_wait(self):
        assert retry_after(ResourceExhausted(GOOGLE_429), attempt=1, max_wait=5.0) == 5.0

    def test_exponential_backoff_when_the_server_says_nothing(self):
        plain = RateLimitError("429")
        assert retry_after(plain, attempt=1, max_wait=70.0) == 4.0          # 2 * 2**1
        assert retry_after(plain, attempt=2, max_wait=70.0) == 8.0
        assert retry_after(plain, attempt=3, max_wait=10.0) == 10.0         # capped


class TestIsRateLimit:
    def test_the_openai_clients_class(self):
        assert is_rate_limit(RateLimitError("429"))

    def test_the_google_clients_class(self):
        assert is_rate_limit(ResourceExhausted("429"))

    def test_a_429_status_code_on_any_class(self):
        error = Boom("too many")
        error.status_code = 429                                         # type: ignore[attr-defined]
        assert is_rate_limit(error)

    def test_anything_else_is_not_a_rate_limit(self):
        """Deliberately strict: a loose match would retry failures that will never succeed."""
        assert not is_rate_limit(Boom("the model returned no candidates"))
        assert not is_rate_limit(ValueError("429 is in this message but it is not an http code"))


class TestAcallWithRetry:
    @pytest.mark.asyncio
    async def test_returns_the_value_and_claims_a_slot_first(self):
        limiter = RateLimiter(0)
        claimed = []
        limiter.acquire = lambda: claimed.append(1)                     # type: ignore[method-assign]

        async def call():
            return "answered"

        got = await acall_with_retry(call, limiter=limiter, retries=2, max_wait=0.0)
        assert got == "answered"
        assert len(claimed) == 1

    @pytest.mark.asyncio
    async def test_retries_a_rate_limit_and_pushes_the_schedule_back(self):
        limiter = RateLimiter(0)
        penalties = []
        limiter.penalise = penalties.append                             # type: ignore[method-assign]
        attempts = []

        async def call():
            attempts.append(1)
            if len(attempts) == 1:
                raise ResourceExhausted(GOOGLE_429)
            return "answered on the second"

        got = await acall_with_retry(call, limiter=limiter, retries=2, max_wait=0.0)
        assert got == "answered on the second"
        assert len(attempts) == 2
        # max_wait 0 keeps the test instant; the penalty is still recorded, so the
        # schedule moves even when this run chooses not to sleep for it.
        assert penalties == [0.0]

    @pytest.mark.asyncio
    async def test_reraises_once_the_attempts_are_spent(self):
        async def call():
            raise ResourceExhausted(GOOGLE_429)

        with pytest.raises(ResourceExhausted):
            await acall_with_retry(call, limiter=RateLimiter(0), retries=1, max_wait=0.0)

    @pytest.mark.asyncio
    async def test_does_not_retry_an_error_that_is_not_a_rate_limit(self):
        attempts = []

        async def call():
            attempts.append(1)
            raise Boom("no candidates")

        with pytest.raises(Boom):
            await acall_with_retry(call, limiter=RateLimiter(0), retries=3, max_wait=0.0)
        assert len(attempts) == 1


# The message Google raises when the DAILY cap is gone, not the per-minute one. Verbatim from
# the run that hit it: a 30-question answer-level arm, after ~500 calls in a day.
GOOGLE_DAILY = (
    "429 You exceeded your current quota. "
    "* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests"
    ", limit: 500, model: gemini-3.5-flash-lite, quota_id: "
    "GenerateRequestsPerDayPerProjectPerModel-FreeTier. retry_delay { seconds: 69695 }"
)


class TestADelayBeyondTheCeiling:
    """A daily cap is not a pace, and retrying it three times only wastes the attempts.

    Measured 2026-12-10: the free tier allows 500 generate requests a DAY, and the day's
    answer-level arms spent them. The provider asked for 69695 s - 19 hours - which no run
    can wait for, and the old loop retried three times at the 70 s ceiling before failing.
    """

    def test_requested_delay_is_reported_unclamped(self):
        from core.llm_retry import requested_delay

        assert requested_delay(ResourceExhausted(GOOGLE_DAILY)) == 69695.0
        assert requested_delay(ResourceExhausted(GOOGLE_429)) == 15.480183861
        assert requested_delay(RateLimitError("429 with no number in it")) is None

    def test_retry_after_still_clamps_it_for_the_sleep(self):
        assert retry_after(ResourceExhausted(GOOGLE_DAILY), attempt=1, max_wait=70.0) == 70.0

    @pytest.mark.asyncio
    async def test_a_daily_cap_fails_at_once_instead_of_spending_the_attempts(self):
        attempts = []

        async def call():
            attempts.append(1)
            raise ResourceExhausted(GOOGLE_DAILY)

        with pytest.raises(ResourceExhausted):
            await acall_with_retry(call, limiter=RateLimiter(0), retries=3, max_wait=70.0)
        assert len(attempts) == 1, "19 hours is not a pace problem; do not retry it"

    @pytest.mark.asyncio
    async def test_a_delay_inside_the_ceiling_is_still_retried(self):
        attempts = []

        async def call():
            attempts.append(1)
            if len(attempts) == 1:
                raise ResourceExhausted(GOOGLE_429)        # 15.5 s, under a 70 s ceiling
            return "second"

        got = await acall_with_retry(call, limiter=RateLimiter(0), retries=3, max_wait=0.0)
        assert got == "second" and len(attempts) == 2
