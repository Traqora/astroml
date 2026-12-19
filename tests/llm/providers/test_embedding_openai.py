"""Tests for the OpenAI embedding provider.

Resolves #1383: Validates configuration defaults, availability checks,
and embed/embed_batch behaviour (success, out-of-order response
reassembly, and error paths) using mocks for the OpenAI client so no
network access or API key is required.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from astroml.llm.providers.embedding_base import EmbeddingError
from astroml.llm.providers.embedding_openai import OpenAIEmbeddingProvider


class TestOpenAIEmbeddingProviderInit:
    """Unit tests for provider construction and configuration."""

    def test_defaults(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        provider = OpenAIEmbeddingProvider()
        assert provider.name == "openai"
        assert provider.model == "text-embedding-3-small"
        assert provider.output_dim == 1536
        assert provider.api_key == ""

    def test_api_key_from_argument_overrides_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
        provider = OpenAIEmbeddingProvider(api_key="explicit-key")
        assert provider.api_key == "explicit-key"

    def test_api_key_falls_back_to_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
        provider = OpenAIEmbeddingProvider()
        assert provider.api_key == "env-key"

    @pytest.mark.parametrize(
        "model,expected_dim",
        [
            ("text-embedding-3-small", 1536),
            ("text-embedding-3-large", 3072),
            ("text-embedding-ada-002", 1536),
            ("some-unknown-model", 1536),
        ],
    )
    def test_output_dim_by_model(self, model, expected_dim):
        provider = OpenAIEmbeddingProvider(model=model)
        assert provider.output_dim == expected_dim


class TestOpenAIEmbeddingProviderAvailability:
    """Tests for is_available()."""

    def test_unavailable_without_api_key(self):
        provider = OpenAIEmbeddingProvider(api_key="")
        with patch.dict("sys.modules", {"openai": MagicMock()}):
            assert provider.is_available() is False

    def test_available_with_api_key_and_package(self):
        provider = OpenAIEmbeddingProvider(api_key="key")
        with patch.dict("sys.modules", {"openai": MagicMock()}):
            assert provider.is_available() is True

    def test_unavailable_when_package_missing(self):
        provider = OpenAIEmbeddingProvider(api_key="key")
        with patch.dict("sys.modules", {"openai": None}):
            assert provider.is_available() is False


class TestOpenAIEmbeddingProviderEmbed:
    """Tests for embed()."""

    def _make_fake_openai_module(self, embedding_items):
        fake_response = MagicMock()
        fake_response.data = embedding_items
        fake_client = MagicMock()
        fake_client.embeddings.create.return_value = fake_response
        fake_module = MagicMock()
        fake_module.OpenAI.return_value = fake_client
        return fake_module, fake_client

    def test_embed_returns_vector(self):
        provider = OpenAIEmbeddingProvider(api_key="key")
        item = MagicMock(embedding=[0.1, 0.2, 0.3])
        fake_module, fake_client = self._make_fake_openai_module([item])
        with patch.dict("sys.modules", {"openai": fake_module}):
            result = provider.embed("hello world")
        assert result == [0.1, 0.2, 0.3]
        fake_client.embeddings.create.assert_called_once_with(
            input=["hello world"], model=provider.model
        )

    def test_embed_raises_when_package_missing(self):
        provider = OpenAIEmbeddingProvider(api_key="key")
        with patch.dict("sys.modules", {"openai": None}):
            with pytest.raises(EmbeddingError, match="openai package not installed"):
                provider.embed("hello")

    def test_embed_wraps_client_errors(self):
        provider = OpenAIEmbeddingProvider(api_key="key")
        fake_module = MagicMock()
        fake_module.OpenAI.side_effect = RuntimeError("boom")
        with patch.dict("sys.modules", {"openai": fake_module}):
            with pytest.raises(EmbeddingError, match="OpenAI embed failed"):
                provider.embed("hello")


class TestOpenAIEmbeddingProviderEmbedBatch:
    """Tests for embed_batch()."""

    def test_embed_batch_empty_list_returns_empty(self):
        provider = OpenAIEmbeddingProvider(api_key="key")
        assert provider.embed_batch([]) == []

    def test_embed_batch_returns_vectors_in_input_order(self):
        provider = OpenAIEmbeddingProvider(api_key="key")
        # API may return results out of order; the provider must sort by index.
        item_b = MagicMock(embedding=[0.3, 0.4], index=1)
        item_a = MagicMock(embedding=[0.1, 0.2], index=0)
        fake_response = MagicMock()
        fake_response.data = [item_b, item_a]
        fake_client = MagicMock()
        fake_client.embeddings.create.return_value = fake_response
        fake_module = MagicMock()
        fake_module.OpenAI.return_value = fake_client
        with patch.dict("sys.modules", {"openai": fake_module}):
            result = provider.embed_batch(["a", "b"])
        assert result == [[0.1, 0.2], [0.3, 0.4]]

    def test_embed_batch_raises_when_package_missing(self):
        provider = OpenAIEmbeddingProvider(api_key="key")
        with patch.dict("sys.modules", {"openai": None}):
            with pytest.raises(EmbeddingError, match="openai package not installed"):
                provider.embed_batch(["a"])

    def test_embed_batch_wraps_client_errors(self):
        provider = OpenAIEmbeddingProvider(api_key="key")
        fake_module = MagicMock()
        fake_module.OpenAI.side_effect = RuntimeError("boom")
        with patch.dict("sys.modules", {"openai": fake_module}):
            with pytest.raises(EmbeddingError, match="OpenAI embed_batch failed"):
                provider.embed_batch(["a"])
