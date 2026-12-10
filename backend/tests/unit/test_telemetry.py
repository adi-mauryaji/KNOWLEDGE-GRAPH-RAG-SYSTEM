"""Tracing: one line a stage, with the numbers that explain the time it took.

ADR-003 names tracing but no port existed, so the only latency figure anyone had was the
whole question - 6380 ms a question on the corpus set, with nothing to say which stage spent
it. These spans are what turns that into a breakdown, and they are the standard library:
ADR-003's budget for this phase bought no new library (decided 2026-12-10).
"""
import pytest

from core.telemetry import LogTelemetry, NullTelemetry


class _Clock:
    """A clock that only moves when a test says so, so durations are exact."""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock():
    return _Clock()


@pytest.fixture
def lines():
    return []


@pytest.fixture
def telemetry(clock, lines):
    return LogTelemetry(emit=lines.append, clock=clock)


class TestSpan:
    def test_a_span_reports_its_name_and_how_long_it_took(self, telemetry, clock, lines):
        with telemetry.span("rerank"):
            clock.advance(0.812)

        assert len(lines) == 1
        assert "rerank" in lines[0]
        assert "812.0ms" in lines[0]

    def test_fields_given_at_the_start_are_reported(self, telemetry, lines):
        with telemetry.span("dense", top_k=40):
            pass

        assert "top_k=40" in lines[0]

    def test_fields_set_during_the_span_are_reported(self, telemetry, lines):
        """The interesting numbers - how many chunks came back - are only known at the end."""
        with telemetry.span("dense") as span:
            span.set(found=37)

        assert "found=37" in lines[0]

    def test_nested_spans_share_the_outer_spans_trace(self, telemetry, lines):
        with telemetry.span("query"):
            with telemetry.span("dense"):
                pass
            with telemetry.span("rerank"):
                pass

        assert len(lines) == 3
        traces = {line.split("trace=")[1].split()[0] for line in lines}
        assert len(traces) == 1, "a question's stages belong to one trace"

    def test_two_queries_get_different_traces(self, telemetry, lines):
        with telemetry.span("query"):
            pass
        with telemetry.span("query"):
            pass

        first, second = (line.split("trace=")[1].split()[0] for line in lines)
        assert first != second

    def test_the_inner_span_closes_before_the_outer_one(self, telemetry, lines):
        with telemetry.span("query"):
            with telemetry.span("dense"):
                pass

        assert [line.split()[0] for line in lines] == ["dense", "query"]

    def test_a_failing_stage_is_still_reported_and_the_error_propagates(self, telemetry, lines):
        with pytest.raises(ValueError):
            with telemetry.span("llm"):
                raise ValueError("no candidates")

        assert "error=ValueError" in lines[0]

    def test_nothing_is_emitted_while_the_span_is_open(self, telemetry, lines):
        """A line a stage, written when the stage ends: a span is not two half-records."""
        with telemetry.span("dense"):
            assert lines == []


class TestNullTelemetry:
    def test_records_nothing_and_still_hands_back_a_usable_span(self):
        """The default, so a service never needs `if self.telemetry is not None`."""
        null = NullTelemetry()
        with null.span("dense", top_k=5) as span:
            span.set(found=3)
