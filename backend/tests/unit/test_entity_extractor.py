import pytest
from unittest.mock import patch, MagicMock
from openai import RateLimitError
from graph.entity_extractor import EntityExtractor, RateLimiter
from utils.config import get_settings
import json

class TestEntityExtractor:

    @patch('graph.entity_extractor.OpenAI')
    def test_successful_extraction(self, mock_openai):
        """Test valid extraction result"""
        mock_response = {
            "entities": [
                {"name": "BERT", "type": "Technology"},
                {"name": "Google", "type": "Organization"}
            ],
            "relationships": [
                {"source": "BERT", "target": "Google", "type": "CREATED_BY"}
            ]
        }

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value.choices[0].message.content = \
            json.dumps(mock_response)
        mock_openai.return_value = mock_client

        # IMPORTANT: instantiate AFTER the patch is active — see explanation below
        extractor = EntityExtractor()
        result = extractor.extract("BERT was created by Google.", "chunk-1")

        assert len(result.entities) == 2
        assert result.entities[0].name == "BERT"
        assert len(result.relationships) == 1

    @patch('graph.entity_extractor.OpenAI')
    def test_invalid_entity_type_filtered(self, mock_openai):
        """Invalid entity types should be rejected — tests _validate_and_clean directly"""
        extractor = EntityExtractor()
        raw = {
            "entities": [
                {"name": "BERT", "type": "InvalidType"},
                {"name": "Google", "type": "Organization"}
            ],
            "relationships": []
        }
        result = extractor._validate_and_clean(raw, "chunk-1")
        assert len(result.entities) == 1   # Only Organization kept
        assert result.entities[0].name == "Google"

    @patch('graph.entity_extractor.OpenAI')
    def test_self_loop_relationship_rejected(self, mock_openai):
        """Entity cannot have a relationship with itself"""
        extractor = EntityExtractor()
        raw = {
            "entities": [{"name": "BERT", "type": "Technology"}],
            "relationships": [
                {"source": "BERT", "target": "BERT", "type": "RELATED_TO"}
            ]
        }
        result = extractor._validate_and_clean(raw, "chunk-1")
        assert len(result.relationships) == 0

    @patch('graph.entity_extractor.OpenAI')
    def test_uses_configured_max_tokens(self, mock_openai):
        """Token budget comes from settings, not a hardcoded 1000"""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value.choices[0].message.content = \
            '{"entities": [], "relationships": []}'
        mock_openai.return_value = mock_client

        EntityExtractor().extract("Some text.", "chunk-1")

        sent = mock_client.chat.completions.create.call_args.kwargs
        assert sent["max_tokens"] == get_settings().EXTRACTION_MAX_TOKENS

    @patch('graph.entity_extractor.OpenAI')
    def test_cut_off_output_is_flagged(self, mock_openai, caplog):
        """finish_reason=length → warning logged, chunk returns no entities"""
        mock_client = MagicMock()
        choice = mock_client.chat.completions.create.return_value.choices[0]
        choice.finish_reason = "length"
        choice.message.content = '{"entities": [{"name": "BE'
        mock_openai.return_value = mock_client

        result = EntityExtractor().extract("BERT was created by Google.", "chunk-1")

        assert result.entities == []
        assert result.error is not None and result.error.startswith("bad JSON")
        assert "EXTRACTION_MAX_TOKENS" in caplog.text


QUOTA_MESSAGE = (
    "Error code: 429 - {'error': {'code': 429, 'message': 'You exceeded your current quota. "
    "[{'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': "
    "[{'quotaMetric': 'generativelanguage.googleapis.com/generate_content_free_tier_requests', "
    "'quotaValue': '15'}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', "
    "'retryDelay': '57s'}]', 'status': 'RESOURCE_EXHAUSTED'}}"
)


DAILY_MESSAGE = (
    "Error code: 429 - {'error': {'code': 429, 'message': 'You exceeded your current quota.', "
    "'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': "
    "'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'quotaMetric': "
    "'generativelanguage.googleapis.com/generate_content_free_tier_requests', 'quotaId': "
    "'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaValue': '500'}]}, "
    "{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '69695s'}]}}"
)


def rate_limit_error(message: str = QUOTA_MESSAGE, headers: dict | None = None) -> RateLimitError:
    """A 429 shaped like the one the Gemini free tier actually returns"""
    response = MagicMock()
    response.status_code = 429
    response.headers = headers if headers is not None else {}
    return RateLimitError(message, response=response, body=None)


class TestExtractionRateLimit:
    """A free-tier 429 must not silently cost a chunk its entities (seen 2026-12-05)"""

    @patch('graph.entity_extractor.OpenAI')
    def test_a_429_is_retried_and_then_succeeds(self, mock_openai):
        mock_client = MagicMock()
        ok = MagicMock()
        ok.choices[0].finish_reason = "stop"
        ok.choices[0].message.content = '{"entities": [{"name": "BERT", "type": "Technology"}], "relationships": []}'
        mock_client.chat.completions.create.side_effect = [rate_limit_error(), ok]
        mock_openai.return_value = mock_client

        extractor = EntityExtractor(rpm=0, retries=3, retry_max_wait=0)
        result = extractor.extract("BERT was created by Google.", "chunk-1")

        assert mock_client.chat.completions.create.call_count == 2
        assert [e.name for e in result.entities] == ["BERT"]
        assert result.error is None

    @patch('graph.entity_extractor.OpenAI')
    def test_retries_run_out_and_the_chunk_reports_the_429(self, mock_openai):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = rate_limit_error()
        mock_openai.return_value = mock_client

        extractor = EntityExtractor(rpm=0, retries=2, retry_max_wait=0)
        result = extractor.extract("BERT was created by Google.", "chunk-1")

        assert mock_client.chat.completions.create.call_count == 3   # 1 try + 2 retries
        assert result.entities == []
        assert result.error is not None and "429" in result.error

    @patch('graph.entity_extractor.OpenAI')
    def test_a_daily_cap_is_not_retried_once_per_chunk(self, mock_openai):
        """19 hours is not a pace problem, and 4024 chunks must not each wait out the cap.

        The free tier allows 500 generate requests a DAY as well as 15 a minute; when the
        day's are gone the server asks for the hours left in it (69695 s, seen 2026-12-10).
        """
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = rate_limit_error(DAILY_MESSAGE)
        mock_openai.return_value = mock_client

        extractor = EntityExtractor(rpm=0, retries=3, retry_max_wait=70.0)
        result = extractor.extract("BERT was created by Google.", "chunk-1")

        assert mock_client.chat.completions.create.call_count == 1
        assert result.entities == [] and result.error is not None

    @patch('graph.entity_extractor.OpenAI')
    def test_wait_comes_from_the_delay_google_asks_for(self, mock_openai):
        extractor = EntityExtractor(rpm=0, retries=3, retry_max_wait=70.0)
        assert extractor._retry_after(rate_limit_error(), attempt=1) == 57.0
        assert extractor._retry_after(
            rate_limit_error("Error code: 429 - please retry in 12.5s"), attempt=1) == 12.5
        assert extractor._retry_after(
            rate_limit_error(headers={"retry-after": "30"}), attempt=1) == 57.0   # body wins, it is larger

    @patch('graph.entity_extractor.OpenAI')
    def test_wait_is_capped_and_falls_back_to_backoff(self, mock_openai):
        extractor = EntityExtractor(rpm=0, retries=3, retry_max_wait=10.0)
        assert extractor._retry_after(rate_limit_error(), attempt=1) == 10.0        # 57s capped
        plain = rate_limit_error("Error code: 429 - too many requests")
        assert extractor._retry_after(plain, attempt=1) == 4.0                      # 2 * 2**1
        assert extractor._retry_after(plain, attempt=2) == 8.0
        assert extractor._retry_after(plain, attempt=3) == 10.0                      # capped again


class TestRateLimiter:

    def test_calls_are_spaced_to_the_rpm_ceiling(self):
        limiter = RateLimiter(rpm=600)        # one call every 0.1s
        with patch('graph.entity_extractor.time.sleep') as sleep:
            for _ in range(4):
                limiter.acquire()
        waits = [call.args[0] for call in sleep.call_args_list]
        assert len(waits) == 3                # the first call goes straight through
        # sleep is patched out, so the queue never drains: slot n is n intervals away
        for n, wait in enumerate(waits, start=1):
            assert 0.1 * n - 0.05 < wait <= 0.1 * n, waits

    def test_rpm_zero_never_sleeps(self):
        limiter = RateLimiter(rpm=0)
        with patch('graph.entity_extractor.time.sleep') as sleep:
            for _ in range(5):
                limiter.acquire()
        sleep.assert_not_called()

    def test_a_penalty_holds_every_later_call_back(self):
        limiter = RateLimiter(rpm=0)
        limiter.penalise(5.0)
        with patch('graph.entity_extractor.time.sleep') as sleep:
            limiter.acquire()
        sleep.assert_not_called()             # rpm 0 means the limiter is off entirely

        limiter = RateLimiter(rpm=600)
        limiter.penalise(2.0)
        with patch('graph.entity_extractor.time.sleep') as sleep:
            limiter.acquire()
        assert 1.5 < sleep.call_args.args[0] <= 2.0
