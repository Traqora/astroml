"""Focused tests for astroml.utils.resilience (#1409)."""

from __future__ import annotations

import time

import pytest

from astroml.utils.exceptions import AstroMLError
from astroml.utils.resilience import (
    CircuitBreaker,
    ErrorTaxonomy,
    FallbackProviderChain,
    with_exponential_backoff,
)


class TestCircuitBreaker:
    def test_starts_closed(self):
        cb = CircuitBreaker()
        assert cb.state == "CLOSED"
        assert cb.can_execute() is True

    def test_opens_after_failure_threshold(self):
        cb = CircuitBreaker(failure_threshold=3)
        for _ in range(3):
            cb.record_failure()
        assert cb.state == "OPEN"
        assert cb.can_execute() is False

    def test_stays_closed_below_threshold(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == "CLOSED"
        assert cb.can_execute() is True

    def test_success_resets_failure_count_and_closes(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        assert cb.failures == 0
        assert cb.state == "CLOSED"

    def test_transitions_to_half_open_after_recovery_timeout(self, monkeypatch):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=10)
        cb.record_failure()
        assert cb.state == "OPEN"

        clock = [cb.last_failure_time]
        monkeypatch.setattr(time, "time", lambda: clock[0])

        clock[0] += 5
        assert cb.can_execute() is False
        assert cb.state == "OPEN"

        clock[0] += 11
        assert cb.can_execute() is True
        assert cb.state == "HALF-OPEN"

    def test_half_open_allows_execution(self):
        cb = CircuitBreaker()
        cb.state = "HALF-OPEN"
        assert cb.can_execute() is True


class TestErrorTaxonomy:
    def test_rate_limit_and_timeout_are_provider_errors(self):
        assert issubclass(ErrorTaxonomy.RateLimitError, ErrorTaxonomy.ProviderError)
        assert issubclass(ErrorTaxonomy.TimeoutError, ErrorTaxonomy.ProviderError)

    def test_auth_server_and_client_errors_are_provider_errors(self):
        assert issubclass(ErrorTaxonomy.AuthError, ErrorTaxonomy.ProviderError)
        assert issubclass(ErrorTaxonomy.ServerError, ErrorTaxonomy.ProviderError)
        assert issubclass(ErrorTaxonomy.ClientError, ErrorTaxonomy.ProviderError)


class TestWithExponentialBackoff:
    def test_returns_result_on_first_success_without_retrying(self, monkeypatch):
        monkeypatch.setattr(time, "sleep", lambda _: None)
        calls = []

        @with_exponential_backoff(max_retries=3)
        def succeeds():
            calls.append(1)
            return "ok"

        assert succeeds() == "ok"
        assert len(calls) == 1

    def test_retries_then_succeeds(self, monkeypatch):
        monkeypatch.setattr(time, "sleep", lambda _: None)
        attempts = {"count": 0}

        @with_exponential_backoff(max_retries=3, base_delay=0.01)
        def flaky():
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise ValueError("transient")
            return "recovered"

        assert flaky() == "recovered"
        assert attempts["count"] == 3

    def test_raises_after_exhausting_retries(self, monkeypatch):
        monkeypatch.setattr(time, "sleep", lambda _: None)
        attempts = {"count": 0}

        @with_exponential_backoff(max_retries=2, base_delay=0.01)
        def always_fails():
            attempts["count"] += 1
            raise ValueError("permanent")

        with pytest.raises(ValueError, match="permanent"):
            always_fails()
        # Initial attempt + max_retries retries = 3 total calls.
        assert attempts["count"] == 3

    def test_only_retries_configured_exception_types(self, monkeypatch):
        monkeypatch.setattr(time, "sleep", lambda _: None)

        @with_exponential_backoff(max_retries=3, exceptions=(ValueError,))
        def raises_type_error():
            raise TypeError("not retryable")

        with pytest.raises(TypeError, match="not retryable"):
            raises_type_error()

    def test_delay_is_capped_at_max_delay(self, monkeypatch):
        monkeypatch.setattr(time, "sleep", lambda _: None)
        sleep_calls = []
        monkeypatch.setattr(time, "sleep", lambda seconds: sleep_calls.append(seconds))

        @with_exponential_backoff(max_retries=5, base_delay=10.0, max_delay=2.0)
        def always_fails():
            raise ValueError("boom")

        with pytest.raises(ValueError):
            always_fails()

        assert all(delay <= 2.0 for delay in sleep_calls)


class TestFallbackProviderChain:
    def test_first_provider_success_is_returned(self):
        def provider_a(*args, **kwargs):
            return "a"

        def provider_b(*args, **kwargs):
            raise AstroMLError("should not be called")

        chain = FallbackProviderChain([provider_a, provider_b])
        assert chain.execute() == "a"

    def test_falls_back_to_next_provider_on_astroml_error(self):
        def provider_a(*args, **kwargs):
            raise AstroMLError("provider a down")

        def provider_b(*args, **kwargs):
            return "b"

        chain = FallbackProviderChain([provider_a, provider_b])
        assert chain.execute() == "b"

    def test_raises_provider_error_when_all_providers_fail(self):
        def provider_a(*args, **kwargs):
            raise AstroMLError("a down")

        def provider_b(*args, **kwargs):
            raise AstroMLError("b down")

        chain = FallbackProviderChain([provider_a, provider_b])
        with pytest.raises(ErrorTaxonomy.ProviderError, match="All fallback providers failed"):
            chain.execute()

    def test_open_circuit_breaker_skips_provider(self):
        call_count = {"a": 0, "b": 0}

        def provider_a(*args, **kwargs):
            call_count["a"] += 1
            raise AstroMLError("a down")

        def provider_b(*args, **kwargs):
            call_count["b"] += 1
            return "b"

        chain = FallbackProviderChain([provider_a, provider_b])
        # Trip provider_a's circuit breaker below its own failure threshold
        # of 5 by calling execute() repeatedly; provider_b always succeeds
        # first after that, so provider_a is skipped once OPEN.
        for _ in range(5):
            chain.circuit_breakers[id(provider_a)].record_failure()
        assert chain.circuit_breakers[id(provider_a)].state == "OPEN"

        result = chain.execute()
        assert result == "b"
        assert call_count["a"] == 0  # skipped, never invoked
        assert call_count["b"] == 1

    def test_non_astroml_exception_propagates_without_fallback(self):
        def provider_a(*args, **kwargs):
            raise ValueError("unexpected")

        def provider_b(*args, **kwargs):
            return "b"

        chain = FallbackProviderChain([provider_a, provider_b])
        with pytest.raises(ValueError, match="unexpected"):
            chain.execute()

    def test_passes_args_and_kwargs_to_provider(self):
        received = {}

        def provider(*args, **kwargs):
            received["args"] = args
            received["kwargs"] = kwargs
            return "ok"

        chain = FallbackProviderChain([provider])
        chain.execute(1, 2, key="value")
        assert received["args"] == (1, 2)
        assert received["kwargs"] == {"key": "value"}
