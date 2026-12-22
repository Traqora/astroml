"""Focused tests for astroml.llm.metrics (#1378)."""

from __future__ import annotations

from prometheus_client import REGISTRY

from astroml.llm.metrics import (
    LLM_COST_USD_TOTAL,
    LLM_PROVIDER_HEALTH,
    LLM_REQUEST_LATENCY_SECONDS,
    LLM_REQUESTS_TOTAL,
    LLM_TOKENS_TOTAL,
)


def _sample(name: str, **labels: str) -> float:
    value = REGISTRY.get_sample_value(name, labels)
    return 0.0 if value is None else value


class TestMetricRegistration:
    def test_metrics_are_registered(self) -> None:
        for name in (
            "astroml_llm_requests_total",
            "astroml_llm_request_latency_seconds",
            "astroml_llm_cost_usd_total",
            "astroml_llm_tokens_total",
            "astroml_llm_provider_health",
        ):
            assert name in REGISTRY._names_to_collectors

    def test_labels_are_declared(self) -> None:
        assert LLM_REQUESTS_TOTAL._labelnames == ("provider", "status")
        assert LLM_REQUEST_LATENCY_SECONDS._labelnames == ("provider",)
        assert LLM_COST_USD_TOTAL._labelnames == ("provider",)
        assert LLM_TOKENS_TOTAL._labelnames == ("provider", "token_type")
        assert LLM_PROVIDER_HEALTH._labelnames == ("provider",)

    def test_latency_histogram_buckets(self) -> None:
        assert LLM_REQUEST_LATENCY_SECONDS._upper_bounds[:-1] == [
            0.05,
            0.1,
            0.25,
            0.5,
            1,
            2.5,
            5,
            10,
            30,
            60,
        ]


class TestRequestsCounter:
    def test_increments_per_provider_and_status(self) -> None:
        before = _sample(
            "astroml_llm_requests_total",
            provider="test_requests_provider",
            status="success",
        )

        LLM_REQUESTS_TOTAL.labels(
            provider="test_requests_provider", status="success"
        ).inc()

        after = _sample(
            "astroml_llm_requests_total",
            provider="test_requests_provider",
            status="success",
        )
        assert after == before + 1

    def test_success_and_error_statuses_are_independent(self) -> None:
        provider = "test_requests_provider_independent"
        LLM_REQUESTS_TOTAL.labels(provider=provider, status="success").inc()

        success = _sample(
            "astroml_llm_requests_total", provider=provider, status="success"
        )
        error = _sample(
            "astroml_llm_requests_total", provider=provider, status="error"
        )
        assert success == 1
        assert error == 0


class TestLatencyHistogram:
    def test_observe_records_a_sample(self) -> None:
        provider = "test_latency_provider"
        count_before = _sample(
            "astroml_llm_request_latency_seconds_count", provider=provider
        )

        LLM_REQUEST_LATENCY_SECONDS.labels(provider=provider).observe(0.42)

        count_after = _sample(
            "astroml_llm_request_latency_seconds_count", provider=provider
        )
        sum_after = _sample(
            "astroml_llm_request_latency_seconds_sum", provider=provider
        )
        assert count_after == count_before + 1
        assert sum_after >= 0.42


class TestCostCounter:
    def test_cost_accumulates(self) -> None:
        provider = "test_cost_provider"
        LLM_COST_USD_TOTAL.labels(provider=provider).inc(0.01)
        LLM_COST_USD_TOTAL.labels(provider=provider).inc(0.02)

        total = _sample("astroml_llm_cost_usd_total", provider=provider)
        assert total == 0.03


class TestTokensCounter:
    def test_prompt_and_completion_tokens_tracked_separately(self) -> None:
        provider = "test_tokens_provider"
        LLM_TOKENS_TOTAL.labels(provider=provider, token_type="prompt").inc(100)
        LLM_TOKENS_TOTAL.labels(provider=provider, token_type="completion").inc(50)

        prompt = _sample(
            "astroml_llm_tokens_total", provider=provider, token_type="prompt"
        )
        completion = _sample(
            "astroml_llm_tokens_total", provider=provider, token_type="completion"
        )
        assert prompt == 100
        assert completion == 50


class TestProviderHealthGauge:
    def test_gauge_can_be_set_healthy_and_unhealthy(self) -> None:
        provider = "test_health_provider"

        LLM_PROVIDER_HEALTH.labels(provider=provider).set(1)
        assert _sample("astroml_llm_provider_health", provider=provider) == 1

        LLM_PROVIDER_HEALTH.labels(provider=provider).set(0)
        assert _sample("astroml_llm_provider_health", provider=provider) == 0
