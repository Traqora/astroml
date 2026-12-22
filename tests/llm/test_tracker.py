"""Focused tests for astroml.llm.tracker (Issue #1392)."""

from __future__ import annotations

import logging

import pytest

from astroml.llm.tracker import COST_RATES, LLMUsageTracker
from astroml.llm.metrics import (
    LLM_COST_USD_TOTAL,
    LLM_REQUEST_LATENCY_SECONDS,
    LLM_REQUESTS_TOTAL,
    LLM_TOKENS_TOTAL,
)


@pytest.fixture
def tracker() -> LLMUsageTracker:
    return LLMUsageTracker()


def _counter_value(counter, **labels) -> float:
    return counter.labels(**labels)._value.get()


class TestRecordUsage:
    def test_computes_cost_for_known_provider(self, tracker: LLMUsageTracker) -> None:
        cost = tracker.record_usage(
            "openai", {"prompt_tokens": 1000, "completion_tokens": 1000}, latency_ms=50.0
        )
        rates = COST_RATES["openai"]
        assert cost == pytest.approx(rates["prompt"] + rates["completion"])

    def test_is_case_insensitive_on_provider_name(self, tracker: LLMUsageTracker) -> None:
        cost = tracker.record_usage(
            "OpenAI", {"prompt_tokens": 1000, "completion_tokens": 0}, latency_ms=10.0
        )
        assert cost == pytest.approx(COST_RATES["openai"]["prompt"])

    def test_unknown_provider_costs_nothing(self, tracker: LLMUsageTracker) -> None:
        cost = tracker.record_usage(
            "some-unlisted-provider",
            {"prompt_tokens": 1000, "completion_tokens": 1000},
            latency_ms=10.0,
        )
        assert cost == 0.0

    def test_missing_token_fields_default_to_zero(self, tracker: LLMUsageTracker) -> None:
        cost = tracker.record_usage("openai", {}, latency_ms=10.0)
        assert cost == 0.0
        assert tracker.total_prompt_tokens == 0
        assert tracker.total_completion_tokens == 0

    def test_accumulates_totals_across_calls(self, tracker: LLMUsageTracker) -> None:
        tracker.record_usage(
            "anthropic", {"prompt_tokens": 500, "completion_tokens": 100}, latency_ms=10.0
        )
        tracker.record_usage(
            "anthropic", {"prompt_tokens": 250, "completion_tokens": 50}, latency_ms=10.0
        )
        assert tracker.total_prompt_tokens == 750
        assert tracker.total_completion_tokens == 150
        rates = COST_RATES["anthropic"]
        expected = (750 / 1000.0) * rates["prompt"] + (150 / 1000.0) * rates["completion"]
        assert tracker.total_cost == pytest.approx(expected)

    def test_returns_the_per_call_cost_not_the_running_total(
        self, tracker: LLMUsageTracker
    ) -> None:
        first = tracker.record_usage(
            "huggingface", {"prompt_tokens": 1000, "completion_tokens": 0}, latency_ms=10.0
        )
        second = tracker.record_usage(
            "huggingface", {"prompt_tokens": 1000, "completion_tokens": 0}, latency_ms=10.0
        )
        assert first == pytest.approx(second)
        assert tracker.total_cost == pytest.approx(first + second)

    def test_updates_request_counter_with_success_status(
        self, tracker: LLMUsageTracker
    ) -> None:
        before = _counter_value(LLM_REQUESTS_TOTAL, provider="metrics-success-provider", status="success")
        tracker.record_usage(
            "metrics-success-provider", {"prompt_tokens": 10, "completion_tokens": 5}, latency_ms=25.0
        )
        after = _counter_value(LLM_REQUESTS_TOTAL, provider="metrics-success-provider", status="success")
        assert after == before + 1

    def test_updates_latency_histogram_in_seconds(self, tracker: LLMUsageTracker) -> None:
        provider = "metrics-latency-provider"
        before = LLM_REQUEST_LATENCY_SECONDS.labels(provider=provider)._sum.get()
        tracker.record_usage(provider, {"prompt_tokens": 1, "completion_tokens": 1}, latency_ms=2000.0)
        after = LLM_REQUEST_LATENCY_SECONDS.labels(provider=provider)._sum.get()
        assert after == pytest.approx(before + 2.0)

    def test_updates_cost_and_token_counters(self, tracker: LLMUsageTracker) -> None:
        provider = "metrics-cost-provider"
        cost_before = _counter_value(LLM_COST_USD_TOTAL, provider=provider)
        prompt_before = _counter_value(LLM_TOKENS_TOTAL, provider=provider, token_type="prompt")
        completion_before = _counter_value(
            LLM_TOKENS_TOTAL, provider=provider, token_type="completion"
        )

        tracker.record_usage(provider, {"prompt_tokens": 100, "completion_tokens": 40}, latency_ms=5.0)

        assert _counter_value(LLM_COST_USD_TOTAL, provider=provider) == cost_before
        assert (
            _counter_value(LLM_TOKENS_TOTAL, provider=provider, token_type="prompt")
            == prompt_before + 100
        )
        assert (
            _counter_value(LLM_TOKENS_TOTAL, provider=provider, token_type="completion")
            == completion_before + 40
        )

    def test_logs_usage_at_info_level(
        self, tracker: LLMUsageTracker, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="astroml.llm.tracker"):
            tracker.record_usage(
                "openai", {"prompt_tokens": 10, "completion_tokens": 5}, latency_ms=12.5
            )
        assert any("LLM Usage Recorded" in record.message for record in caplog.records)


class TestRecordError:
    def test_increments_error_status_counter(self, tracker: LLMUsageTracker) -> None:
        provider = "metrics-error-provider"
        before = _counter_value(LLM_REQUESTS_TOTAL, provider=provider, status="error")
        tracker.record_error(provider)
        after = _counter_value(LLM_REQUESTS_TOTAL, provider=provider, status="error")
        assert after == before + 1

    def test_does_not_touch_cost_or_token_totals(self, tracker: LLMUsageTracker) -> None:
        tracker.record_error("openai")
        assert tracker.total_cost == 0.0
        assert tracker.total_prompt_tokens == 0
        assert tracker.total_completion_tokens == 0


class TestCheckAlerts:
    def test_warns_once_cost_exceeds_threshold(
        self, tracker: LLMUsageTracker, caplog: pytest.LogCaptureFixture
    ) -> None:
        tracker.alert_threshold = 1.0
        tracker.total_cost = 2.0
        with caplog.at_level(logging.WARNING, logger="astroml.llm.tracker"):
            tracker.check_alerts()
        assert any("LLM Cost Alert" in record.message for record in caplog.records)

    def test_does_not_warn_under_threshold(
        self, tracker: LLMUsageTracker, caplog: pytest.LogCaptureFixture
    ) -> None:
        tracker.alert_threshold = 100.0
        tracker.total_cost = 1.0
        with caplog.at_level(logging.WARNING, logger="astroml.llm.tracker"):
            tracker.check_alerts()
        assert not any("LLM Cost Alert" in record.message for record in caplog.records)

    def test_record_usage_triggers_alert_once_threshold_crossed(
        self, tracker: LLMUsageTracker, caplog: pytest.LogCaptureFixture
    ) -> None:
        tracker.alert_threshold = 0.0001
        with caplog.at_level(logging.WARNING, logger="astroml.llm.tracker"):
            tracker.record_usage(
                "openai", {"prompt_tokens": 1000, "completion_tokens": 1000}, latency_ms=1.0
            )
        assert any("LLM Cost Alert" in record.message for record in caplog.records)


class TestGetSummary:
    def test_summary_reflects_recorded_usage(self, tracker: LLMUsageTracker) -> None:
        tracker.record_usage(
            "openai", {"prompt_tokens": 100, "completion_tokens": 50}, latency_ms=5.0
        )
        summary = tracker.get_summary()
        assert summary["total_prompt_tokens"] == 100
        assert summary["total_completion_tokens"] == 50
        assert summary["total_tokens"] == 150
        assert summary["total_cost"] == pytest.approx(tracker.total_cost)

    def test_summary_on_fresh_tracker_is_all_zero(self, tracker: LLMUsageTracker) -> None:
        summary = tracker.get_summary()
        assert summary == {
            "total_cost": 0.0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
        }
