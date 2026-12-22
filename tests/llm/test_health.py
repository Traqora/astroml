"""Tests for astroml.llm.health (#1375).

Covers provider health-check behavior: unsupported providers, missing API
keys, successful/unsuccessful HTTP responses, and the aggregate
check_all_providers() rollup.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from astroml.llm.health import check_all_providers, check_provider_health
from astroml.utils.exceptions import AstroMLError


class _FakeResponse:
    def __init__(self, status: int):
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


class _FakeSession:
    def __init__(self, response: _FakeResponse):
        self._response = response

    def request(self, **kwargs):
        return self._response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


class _RaisingFakeSession:
    """A session whose request() raises when entered as a context manager."""

    def __init__(self, error: Exception):
        self._error = error

    def request(self, **kwargs):
        return self

    async def __aenter__(self):
        raise self._error

    async def __aexit__(self, *exc_info):
        return False


@pytest.mark.asyncio
class TestCheckProviderHealth:
    async def test_unsupported_provider_returns_unknown(self):
        result = await check_provider_health("not-a-real-provider")

        assert result["status"] == "unknown"
        assert result["provider"] == "not-a-real-provider"
        assert "error" in result

    async def test_missing_api_key_returns_unhealthy(self):
        with patch("astroml.llm.health._get_api_key", return_value=""):
            result = await check_provider_health("openai")

        assert result["status"] == "unhealthy"
        assert result["error"] == "API key not configured"

    async def test_successful_response_is_healthy(self):
        fake_session = _FakeSession(_FakeResponse(200))
        with (
            patch("astroml.llm.health._get_api_key", return_value="fake-key"),
            patch("astroml.llm.health.aiohttp.ClientSession", return_value=fake_session),
        ):
            result = await check_provider_health("openai")

        assert result["status"] == "healthy"
        assert result["http_status"] == 200
        assert result["provider"] == "openai"
        assert "latency_ms" in result

    async def test_non_2xx_response_is_unhealthy(self):
        fake_session = _FakeSession(_FakeResponse(503))
        with (
            patch("astroml.llm.health._get_api_key", return_value="fake-key"),
            patch("astroml.llm.health.aiohttp.ClientSession", return_value=fake_session),
        ):
            result = await check_provider_health("anthropic")

        assert result["status"] == "unhealthy"
        assert result["http_status"] == 503

    async def test_astroml_error_during_request_is_unhealthy(self):
        fake_session = _RaisingFakeSession(AstroMLError("network unreachable"))
        with (
            patch("astroml.llm.health._get_api_key", return_value="fake-key"),
            patch("astroml.llm.health.aiohttp.ClientSession", return_value=fake_session),
        ):
            result = await check_provider_health("openai")

        assert result["status"] == "unhealthy"
        assert result["error"] == "network unreachable"

    async def test_latency_ms_is_non_negative(self):
        fake_session = _FakeSession(_FakeResponse(200))
        with (
            patch("astroml.llm.health._get_api_key", return_value="fake-key"),
            patch("astroml.llm.health.aiohttp.ClientSession", return_value=fake_session),
        ):
            result = await check_provider_health("huggingface")

        assert result["latency_ms"] >= 0


@pytest.mark.asyncio
class TestCheckAllProviders:
    async def test_all_healthy_yields_overall_healthy(self):
        async def fake_check(provider_name, timeout=5.0):
            return {"provider": provider_name, "status": "healthy", "latency_ms": 1.0}

        with patch("astroml.llm.health.check_provider_health", side_effect=fake_check):
            result = await check_all_providers()

        assert result["overall_status"] == "healthy"
        assert set(result["providers"].keys()) == {"openai", "anthropic", "huggingface"}

    async def test_one_unhealthy_yields_overall_degraded(self):
        async def fake_check(provider_name, timeout=5.0):
            status = "unhealthy" if provider_name == "openai" else "healthy"
            return {"provider": provider_name, "status": status, "latency_ms": 1.0}

        with patch("astroml.llm.health.check_provider_health", side_effect=fake_check):
            result = await check_all_providers()

        assert result["overall_status"] == "degraded"
        assert result["providers"]["openai"]["status"] == "unhealthy"

    async def test_includes_checked_at_timestamp(self):
        async def fake_check(provider_name, timeout=5.0):
            return {"provider": provider_name, "status": "healthy", "latency_ms": 1.0}

        with patch("astroml.llm.health.check_provider_health", side_effect=fake_check):
            result = await check_all_providers()

        assert "checked_at" in result
        assert result["checked_at"].endswith("Z")

    async def test_checks_all_known_providers(self):
        calls = []

        async def fake_check(provider_name, timeout=5.0):
            calls.append(provider_name)
            return {"provider": provider_name, "status": "healthy", "latency_ms": 1.0}

        with patch("astroml.llm.health.check_provider_health", side_effect=fake_check):
            await check_all_providers()

        assert sorted(calls) == ["anthropic", "huggingface", "openai"]
