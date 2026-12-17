"""Tests for astroml.tracking.llm_usage_tracker (Issue #1405)."""

from __future__ import annotations

import pytest

from astroml.tracking.llm_usage_tracker import LLMPrices, LLMUsage, LLMUsageTracker


@pytest.fixture
def tracker(tmp_path) -> LLMUsageTracker:
    return LLMUsageTracker(
        enabled=True,
        ring_buffer_size=10,
        log_path=str(tmp_path / "llm_usage.jsonl"),
    )


class TestLLMPrices:
    """Tests for LLMPrices.estimate_cost_usd."""

    def test_estimate_cost(self) -> None:
        prices = LLMPrices(prompt_usd_per_1k=0.01, completion_usd_per_1k=0.03)
        cost = prices.estimate_cost_usd(prompt_tokens=1000, completion_tokens=1000)
        assert cost == pytest.approx(0.04)

    def test_zero_tokens_costs_nothing(self) -> None:
        prices = LLMPrices(prompt_usd_per_1k=0.01, completion_usd_per_1k=0.03)
        assert prices.estimate_cost_usd(prompt_tokens=0, completion_tokens=0) == 0.0


class TestRecordCall:
    """Tests for LLMUsageTracker.record_call."""

    def test_returns_usage_with_resolved_fields(self, tracker: LLMUsageTracker) -> None:
        usage = tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=100,
            completion_tokens=50,
            latency_s=0.5,
            cost_usd=0.01,
        )
        assert isinstance(usage, LLMUsage)
        assert usage.provider == "openai"
        assert usage.model == "gpt-4"
        assert usage.prompt_tokens == 100
        assert usage.completion_tokens == 50
        assert usage.total_tokens == 150
        assert usage.cost_usd == 0.01

    def test_uses_configured_prices_when_cost_not_provided(self, tmp_path) -> None:
        prices = {"openai:gpt-4": LLMPrices(prompt_usd_per_1k=0.01, completion_usd_per_1k=0.03)}
        tracker = LLMUsageTracker(
            enabled=True, prices=prices, log_path=str(tmp_path / "usage.jsonl")
        )
        usage = tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=1000,
            completion_tokens=1000,
            latency_s=0.2,
        )
        assert usage.cost_usd == pytest.approx(0.04)

    def test_raises_when_cost_missing_and_no_prices_configured(
        self, tracker: LLMUsageTracker
    ) -> None:
        with pytest.raises(ValueError, match="cost_usd missing"):
            tracker.record_call(
                provider="unknown",
                model="unknown-model",
                prompt_tokens=10,
                completion_tokens=10,
                latency_s=0.1,
            )

    def test_falls_back_to_model_name_price_lookup(self, tmp_path) -> None:
        prices = {"gpt-4": LLMPrices(prompt_usd_per_1k=0.02, completion_usd_per_1k=0.04)}
        tracker = LLMUsageTracker(
            enabled=True, prices=prices, log_path=str(tmp_path / "usage.jsonl")
        )
        usage = tracker.record_call(
            provider="anyprovider",
            model="gpt-4",
            prompt_tokens=1000,
            completion_tokens=0,
            latency_s=0.1,
        )
        assert usage.cost_usd == pytest.approx(0.02)

    def test_disabled_tracker_still_returns_usage_but_records_nothing(self, tmp_path) -> None:
        tracker = LLMUsageTracker(enabled=False, log_path=str(tmp_path / "usage.jsonl"))
        usage = tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=10,
            completion_tokens=5,
            latency_s=0.1,
            cost_usd=0.001,
        )
        assert usage.total_tokens == 15
        assert tracker.recent_calls() == []

    def test_writes_jsonl_log_entry(self, tracker: LLMUsageTracker, tmp_path) -> None:
        tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=10,
            completion_tokens=5,
            latency_s=0.1,
            cost_usd=0.001,
            request_id="req-1",
            user_id="user-1",
            session_id="sess-1",
        )
        log_path = tracker._log_path
        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 1
        assert "req-1" in lines[0]

    def test_records_in_recent_calls(self, tracker: LLMUsageTracker) -> None:
        tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=10,
            completion_tokens=5,
            latency_s=0.1,
            cost_usd=0.001,
        )
        recent = tracker.recent_calls()
        assert len(recent) == 1
        assert recent[0]["provider"] == "openai"
        assert recent[0]["total_tokens"] == 15


class TestRingBuffer:
    """Tests for the ring-buffer behavior of recorded events."""

    def test_ring_buffer_caps_at_configured_size(self, tmp_path) -> None:
        tracker = LLMUsageTracker(
            enabled=True, ring_buffer_size=3, log_path=str(tmp_path / "usage.jsonl")
        )
        for i in range(5):
            tracker.record_call(
                provider="openai",
                model="gpt-4",
                prompt_tokens=i,
                completion_tokens=0,
                latency_s=0.0,
                cost_usd=0.0,
            )
        recent = tracker.recent_calls(limit=10)
        assert len(recent) == 3

    def test_ring_buffer_drops_oldest_first(self, tmp_path) -> None:
        tracker = LLMUsageTracker(
            enabled=True, ring_buffer_size=2, log_path=str(tmp_path / "usage.jsonl")
        )
        for i in range(4):
            tracker.record_call(
                provider="openai",
                model="gpt-4",
                prompt_tokens=i,
                completion_tokens=0,
                latency_s=0.0,
                cost_usd=0.0,
            )
        recent = tracker.recent_calls(limit=10)
        assert [event["prompt_tokens"] for event in recent] == [2, 3]


class TestRecentCalls:
    """Tests for LLMUsageTracker.recent_calls limit handling."""

    def test_zero_limit_returns_empty(self, tracker: LLMUsageTracker) -> None:
        tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=1,
            completion_tokens=1,
            latency_s=0.0,
            cost_usd=0.0,
        )
        assert tracker.recent_calls(limit=0) == []

    def test_negative_limit_returns_empty(self, tracker: LLMUsageTracker) -> None:
        tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=1,
            completion_tokens=1,
            latency_s=0.0,
            cost_usd=0.0,
        )
        assert tracker.recent_calls(limit=-1) == []

    def test_limit_smaller_than_buffer_returns_most_recent(self, tracker: LLMUsageTracker) -> None:
        for i in range(3):
            tracker.record_call(
                provider="openai",
                model="gpt-4",
                prompt_tokens=i,
                completion_tokens=0,
                latency_s=0.0,
                cost_usd=0.0,
            )
        recent = tracker.recent_calls(limit=1)
        assert len(recent) == 1
        assert recent[0]["prompt_tokens"] == 2


class TestCostAlertCallback:
    """Tests for register_cost_alert_callback and budget-exceeded triggering."""

    def test_callback_invoked_when_budget_exceeded(self, tmp_path) -> None:
        tracker = LLMUsageTracker(
            enabled=True,
            alert_budget_usd_per_window=0.05,
            alert_window_s=3600,
            log_path=str(tmp_path / "usage.jsonl"),
        )
        alerts = []
        tracker.register_cost_alert_callback(alerts.append)

        tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=1,
            completion_tokens=1,
            latency_s=0.0,
            cost_usd=0.1,
        )

        assert len(alerts) == 1
        assert alerts[0]["type"] == "llm_cost_budget_exceeded"
        assert alerts[0]["budget_usd"] == 0.05

    def test_callback_not_invoked_under_budget(self, tmp_path) -> None:
        tracker = LLMUsageTracker(
            enabled=True,
            alert_budget_usd_per_window=1.0,
            alert_window_s=3600,
            log_path=str(tmp_path / "usage.jsonl"),
        )
        alerts = []
        tracker.register_cost_alert_callback(alerts.append)

        tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=1,
            completion_tokens=1,
            latency_s=0.0,
            cost_usd=0.01,
        )

        assert alerts == []

    def test_callback_exception_does_not_propagate(self, tmp_path) -> None:
        tracker = LLMUsageTracker(
            enabled=True,
            alert_budget_usd_per_window=0.01,
            alert_window_s=3600,
            log_path=str(tmp_path / "usage.jsonl"),
        )

        def bad_callback(alert: dict) -> None:
            raise RuntimeError("boom")

        tracker.register_cost_alert_callback(bad_callback)

        # Should not raise despite the callback failing.
        usage = tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=1,
            completion_tokens=1,
            latency_s=0.0,
            cost_usd=0.02,
        )
        assert usage.cost_usd == 0.02

    def test_window_resets_cost_after_window_elapses(self, tmp_path) -> None:
        tracker = LLMUsageTracker(
            enabled=True,
            alert_budget_usd_per_window=1.0,
            alert_window_s=0,
            log_path=str(tmp_path / "usage.jsonl"),
        )
        tracker.record_call(
            provider="openai",
            model="gpt-4",
            prompt_tokens=1,
            completion_tokens=1,
            latency_s=0.0,
            cost_usd=0.5,
        )
        # With alert_window_s=0, every call's elapsed-time check fires
        # immediately after the cost is added, so the window resets to 0
        # right away instead of accumulating across calls.
        assert tracker._window_cost_usd == pytest.approx(0.0)
