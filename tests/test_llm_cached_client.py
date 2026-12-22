"""Focused tests for astroml.llm.llm_cached_client (#1376)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from astroml.llm.llm_cached_client import (
    LLMCachedClient,
    LLMCachedClientConfig,
    get_semantic_cache_metrics,
)
from astroml.utils.exceptions import AstroMLError


def _make_client(**config_kwargs) -> tuple[LLMCachedClient, MagicMock, MagicMock]:
    """Build an LLMCachedClient with every external dependency mocked out.

    Returns (client, provider_mock, redis_client_mock). The semantic cache
    itself is replaced with a MagicMock after construction so tests can
    control lookup()/store() directly without touching real Redis or
    embedding logic.
    """
    provider = MagicMock()
    embedding_provider = MagicMock()
    redis_cache = MagicMock()
    redis_client = MagicMock()
    redis_cache.client = redis_client

    config = LLMCachedClientConfig(**config_kwargs) if config_kwargs else LLMCachedClientConfig()

    client = LLMCachedClient(
        provider,
        embedding_provider=embedding_provider,
        config=config,
        redis_cache=redis_cache,
    )
    client._semantic_cache = MagicMock()
    return client, provider, redis_client


class TestCacheHit:
    def test_returns_cached_response_without_calling_provider(self) -> None:
        client, provider, redis_client = _make_client()
        cached_hit = SimpleNamespace(response={"text": "cached answer"})
        client._semantic_cache.lookup.return_value = (cached_hit, 1.5)

        result = client.complete(model="gpt-test", prompt="hello")

        assert result == {"text": "cached answer"}
        provider.complete.assert_not_called()

    def test_hit_increments_hits_metric(self) -> None:
        client, _provider, redis_client = _make_client()
        cached_hit = SimpleNamespace(response="cached")
        client._semantic_cache.lookup.return_value = (cached_hit, 2.0)

        client.complete(model="gpt-test", prompt="hello")

        hit_calls = [
            call
            for call in redis_client.incrby.call_args_list
            if call.args[0].endswith(":hits")
        ]
        assert len(hit_calls) == 1

    def test_hit_with_none_response_falls_through_to_miss(self) -> None:
        client, provider, _redis_client = _make_client()
        cached_hit = SimpleNamespace(response=None)
        client._semantic_cache.lookup.return_value = (cached_hit, 1.0)
        provider.complete.return_value = "fresh answer"

        result = client.complete(model="gpt-test", prompt="hello")

        assert result == "fresh answer"
        provider.complete.assert_called_once()


class TestCacheMiss:
    def test_calls_provider_and_stores_result(self) -> None:
        client, provider, _redis_client = _make_client()
        client._semantic_cache.lookup.return_value = (None, 3.0)
        provider.complete.return_value = "fresh answer"

        result = client.complete(model="gpt-test", prompt="new prompt")

        assert result == "fresh answer"
        provider.complete.assert_called_once_with(
            model="gpt-test", prompt="new prompt", request_id=_any_str()
        )
        client._semantic_cache.store.assert_called_once()

    def test_miss_increments_misses_metric(self) -> None:
        client, provider, redis_client = _make_client()
        client._semantic_cache.lookup.return_value = (None, 1.0)
        provider.complete.return_value = "ok"

        client.complete(model="gpt-test", prompt="new prompt")

        miss_calls = [
            call
            for call in redis_client.incrby.call_args_list
            if call.args[0].endswith(":misses")
        ]
        assert len(miss_calls) == 1

    def test_store_failure_is_swallowed_and_response_still_returned(self) -> None:
        client, provider, _redis_client = _make_client()
        client._semantic_cache.lookup.return_value = (None, 1.0)
        provider.complete.return_value = "ok despite store failure"
        client._semantic_cache.store.side_effect = AstroMLError("store failed")

        result = client.complete(model="gpt-test", prompt="new prompt")

        assert result == "ok despite store failure"

    def test_generates_a_request_id_when_not_provided(self) -> None:
        client, provider, _redis_client = _make_client()
        client._semantic_cache.lookup.return_value = (None, 1.0)
        provider.complete.return_value = "ok"

        client.complete(model="gpt-test", prompt="new prompt")

        _, kwargs = provider.complete.call_args
        assert kwargs["request_id"]
        assert isinstance(kwargs["request_id"], str)

    def test_uses_provided_request_id(self) -> None:
        client, provider, _redis_client = _make_client()
        client._semantic_cache.lookup.return_value = (None, 1.0)
        provider.complete.return_value = "ok"

        client.complete(model="gpt-test", prompt="new prompt", request_id="req-123")

        _, kwargs = provider.complete.call_args
        assert kwargs["request_id"] == "req-123"


class TestMetricRecording:
    def test_redis_errors_during_increment_are_swallowed(self) -> None:
        client, provider, redis_client = _make_client()
        client._semantic_cache.lookup.return_value = (None, 1.0)
        provider.complete.return_value = "ok"
        redis_client.incrby.side_effect = AstroMLError("redis down")
        redis_client.pipeline.side_effect = AstroMLError("redis down")

        # Should not raise even though every Redis call fails.
        result = client.complete(model="gpt-test", prompt="new prompt")
        assert result == "ok"

    def test_observe_ms_pipelines_sum_and_count(self) -> None:
        client, provider, redis_client = _make_client()
        client._semantic_cache.lookup.return_value = (None, 1.0)
        provider.complete.return_value = "ok"
        pipe = MagicMock()
        redis_client.pipeline.return_value = pipe

        client.complete(model="gpt-test", prompt="new prompt")

        pipe.incrbyfloat.assert_called()
        pipe.incrby.assert_called()
        pipe.execute.assert_called()


class TestGetSemanticCacheMetrics:
    def test_computes_hit_rate_and_avg_lookup(self) -> None:
        redis_cache = MagicMock()
        redis_client = MagicMock()
        redis_cache.client = redis_client

        def fake_get(key: str):
            values = {
                "llm:semantic:metrics:hits": "8",
                "llm:semantic:metrics:misses": "2",
                "llm:semantic:metrics:lookup_ms_sum": "50.0",
                "llm:semantic:metrics:lookup_ms_n": "10",
            }
            return values.get(key)

        redis_client.get.side_effect = fake_get

        result = get_semantic_cache_metrics(redis_cache=redis_cache)

        assert result["hits"] == 8
        assert result["misses"] == 2
        assert result["total_lookups"] == 10
        assert result["hit_rate"] == 0.8
        assert result["avg_lookup_ms"] == 5.0

    def test_returns_zeros_when_no_data_present(self) -> None:
        redis_cache = MagicMock()
        redis_client = MagicMock()
        redis_cache.client = redis_client
        redis_client.get.return_value = None

        result = get_semantic_cache_metrics(redis_cache=redis_cache)

        assert result == {
            "hits": 0,
            "misses": 0,
            "hit_rate": 0.0,
            "avg_lookup_ms": 0.0,
            "total_lookups": 0,
        }

    def test_redis_errors_are_treated_as_zero(self) -> None:
        redis_cache = MagicMock()
        redis_client = MagicMock()
        redis_cache.client = redis_client
        redis_client.get.side_effect = AstroMLError("redis down")

        result = get_semantic_cache_metrics(redis_cache=redis_cache)

        assert result["hits"] == 0
        assert result["misses"] == 0
        assert result["hit_rate"] == 0.0


def _any_str():
    """Small helper so request_id assertions below read naturally."""
    return _AnyStr()


class _AnyStr:
    def __eq__(self, other: object) -> bool:
        return isinstance(other, str)
