"""Tests for the LLM provider factory.

Resolves #1385: Validates provider resolution (explicit name, env var,
config default), unknown-provider rejection, API-key resolution precedence,
and fallback-chain construction (including skipping the primary and
unknown names, and tolerating a fallback that fails to initialize), mocking
config/secrets lookups and the provider classes so no network access or
API keys are required.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from astroml.llm.providers.factory import get_llm_provider
from astroml.utils.exceptions import AstroMLError


def _make_settings(default_provider="openai", fallback_chain=None):
    settings = MagicMock()
    settings.default_provider = default_provider
    settings.fallback_chain = fallback_chain or []
    return settings


class TestGetLlmProviderResolution:
    """Tests for resolving which provider class to instantiate."""

    def test_uses_explicit_provider_name(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        with (
            patch("astroml.llm.config.llm_settings", _make_settings()),
            patch("astroml.llm.secrets.get_api_key", return_value="key"),
        ):
            provider = get_llm_provider("local")
        assert provider.__class__.__name__ == "LocalProvider"

    def test_falls_back_to_env_var_when_no_explicit_name(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "local")
        with (
            patch("astroml.llm.config.llm_settings", _make_settings()),
            patch("astroml.llm.secrets.get_api_key", return_value="key"),
        ):
            provider = get_llm_provider()
        assert provider.__class__.__name__ == "LocalProvider"

    def test_falls_back_to_config_default_when_no_name_or_env(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        with (
            patch("astroml.llm.config.llm_settings", _make_settings(default_provider="local")),
            patch("astroml.llm.secrets.get_api_key", return_value="key"),
        ):
            provider = get_llm_provider()
        assert provider.__class__.__name__ == "LocalProvider"

    def test_provider_name_is_case_and_whitespace_insensitive(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        with (
            patch("astroml.llm.config.llm_settings", _make_settings()),
            patch("astroml.llm.secrets.get_api_key", return_value="key"),
        ):
            provider = get_llm_provider("  LOCAL  ")
        assert provider.__class__.__name__ == "LocalProvider"

    def test_raises_value_error_for_unknown_provider(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        with patch("astroml.llm.config.llm_settings", _make_settings()):
            with pytest.raises(ValueError, match="Unknown LLM provider"):
                get_llm_provider("not-a-real-provider")


class TestGetLlmProviderApiKey:
    """Tests for API-key resolution precedence."""

    def test_explicit_api_key_kwarg_takes_precedence(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        with (
            patch("astroml.llm.config.llm_settings", _make_settings()),
            patch("astroml.llm.secrets.get_api_key") as mock_get_key,
        ):
            provider = get_llm_provider("local", api_key="explicit-key")
        mock_get_key.assert_not_called()
        assert provider.api_key == "explicit-key"

    def test_falls_back_to_get_api_key_when_not_provided(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        with (
            patch("astroml.llm.config.llm_settings", _make_settings()),
            patch("astroml.llm.secrets.get_api_key", return_value="resolved-key") as mock_get_key,
        ):
            provider = get_llm_provider("local")
        mock_get_key.assert_called_once_with("local")
        assert provider.api_key == "resolved-key"


class TestGetLlmProviderFallbackChain:
    """Tests for fallback_providers construction."""

    def test_builds_fallback_providers_from_chain(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        settings = _make_settings(fallback_chain=["huggingface"])
        with (
            patch("astroml.llm.config.llm_settings", settings),
            patch("astroml.llm.secrets.get_api_key", return_value="key"),
        ):
            provider = get_llm_provider("local")
        assert len(provider.fallback_providers) == 1
        assert provider.fallback_providers[0].__class__.__name__ == "HuggingFaceProvider"

    def test_skips_primary_provider_in_fallback_chain(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        settings = _make_settings(fallback_chain=["local", "huggingface"])
        with (
            patch("astroml.llm.config.llm_settings", settings),
            patch("astroml.llm.secrets.get_api_key", return_value="key"),
        ):
            provider = get_llm_provider("local")
        assert len(provider.fallback_providers) == 1
        assert provider.fallback_providers[0].__class__.__name__ == "HuggingFaceProvider"

    def test_skips_unknown_fallback_names(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        settings = _make_settings(fallback_chain=["not-a-real-provider"])
        with (
            patch("astroml.llm.config.llm_settings", settings),
            patch("astroml.llm.secrets.get_api_key", return_value="key"),
        ):
            provider = get_llm_provider("local")
        assert provider.fallback_providers == []

    def test_fallback_initialization_failure_is_tolerated(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        settings = _make_settings(fallback_chain=["huggingface"])

        def flaky_get_api_key(name):
            if name == "huggingface":
                raise AstroMLError("no key configured")
            return "key"

        with (
            patch("astroml.llm.config.llm_settings", settings),
            patch("astroml.llm.secrets.get_api_key", side_effect=flaky_get_api_key),
        ):
            provider = get_llm_provider("local")
        assert provider.fallback_providers == []

    def test_empty_fallback_chain_yields_no_fallbacks(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        with (
            patch("astroml.llm.config.llm_settings", _make_settings(fallback_chain=[])),
            patch("astroml.llm.secrets.get_api_key", return_value="key"),
        ):
            provider = get_llm_provider("local")
        assert provider.fallback_providers == []
