"""Tests for the Cohere embedding provider.

Resolves #1380: Validates configuration defaults, availability checks,
and embed/embed_batch behaviour (success and error paths) using mocks
for the Cohere client so no network access or API key is required.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from astroml.llm.providers.embedding_base import EmbeddingError
from astroml.llm.providers.embedding_cohere import CohereEmbeddingProvider


class TestCohereEmbeddingProviderInit:
    """Unit tests for provider construction and configuration."""

    def test_defaults(self, monkeypatch):
        monkeypatch.delenv("COHERE_API_KEY", raising=False)
        provider = CohereEmbeddingProvider()
        assert provider.name == "cohere"
        assert provider.model == "embed-english-v3.0"
        assert provider.input_type == "search_document"
        assert provider.output_dim == 1024
        assert provider.api_key == ""

    def test_api_key_from_argument_overrides_env(self, monkeypatch):
        monkeypatch.setenv("COHERE_API_KEY", "env-key")
        provider = CohereEmbeddingProvider(api_key="explicit-key")
        assert provider.api_key == "explicit-key"

    def test_api_key_falls_back_to_env(self, monkeypatch):
        monkeypatch.setenv("COHERE_API_KEY", "env-key")
        provider = CohereEmbeddingProvider()
        assert provider.api_key == "env-key"

    @pytest.mark.parametrize(
        "model,expected_dim",
        [
            ("embed-english-v3.0", 1024),
            ("embed-multilingual-v3.0", 1024),
            ("embed-english-light-v3.0", 384),
            ("some-unknown-model", 1024),
        ],
    )
    def test_output_dim_by_model(self, model, expected_dim):
        provider = CohereEmbeddingProvider(model=model)
        assert provider.output_dim == expected_dim


class TestCohereEmbeddingProviderAvailability:
    """Tests for is_available()."""

    def test_unavailable_without_api_key(self):
        provider = CohereEmbeddingProvider(api_key="")
        with patch.dict("sys.modules", {"cohere": MagicMock()}):
            assert provider.is_available() is False

    def test_available_with_api_key_and_package(self):
        provider = CohereEmbeddingProvider(api_key="key")
        with patch.dict("sys.modules", {"cohere": MagicMock()}):
            assert provider.is_available() is True

    def test_unavailable_when_package_missing(self):
        provider = CohereEmbeddingProvider(api_key="key")
        with patch.dict("sys.modules", {"cohere": None}):
            assert provider.is_available() is False


class TestCohereEmbeddingProviderEmbed:
    """Tests for embed()."""

    def _make_fake_cohere_module(self, embeddings):
        fake_response = MagicMock()
        fake_response.embeddings = embeddings
        fake_client = MagicMock()
        fake_client.embed.return_value = fake_response
        fake_module = MagicMock()
        fake_module.Client.return_value = fake_client
        return fake_module, fake_client

    def test_embed_returns_vector(self):
        provider = CohereEmbeddingProvider(api_key="key")
        fake_module, fake_client = self._make_fake_cohere_module([[0.1, 0.2, 0.3]])
        with patch.dict("sys.modules", {"cohere": fake_module}):
            result = provider.embed("hello world")
        assert result == [0.1, 0.2, 0.3]
        fake_client.embed.assert_called_once_with(
            texts=["hello world"], model=provider.model, input_type=provider.input_type
        )

    def test_embed_raises_when_package_missing(self):
        provider = CohereEmbeddingProvider(api_key="key")
        with patch.dict("sys.modules", {"cohere": None}):
            with pytest.raises(EmbeddingError, match="cohere package not installed"):
                provider.embed("hello")

    def test_embed_wraps_client_errors(self):
        provider = CohereEmbeddingProvider(api_key="key")
        fake_module = MagicMock()
        fake_module.Client.side_effect = RuntimeError("boom")
        with patch.dict("sys.modules", {"cohere": fake_module}):
            with pytest.raises(EmbeddingError, match="Cohere embed failed"):
                provider.embed("hello")


class TestCohereEmbeddingProviderEmbedBatch:
    """Tests for embed_batch()."""

    def test_embed_batch_empty_list_returns_empty(self):
        provider = CohereEmbeddingProvider(api_key="key")
        assert provider.embed_batch([]) == []

    def test_embed_batch_returns_vectors_in_order(self):
        provider = CohereEmbeddingProvider(api_key="key")
        fake_response = MagicMock()
        fake_response.embeddings = [[0.1, 0.2], [0.3, 0.4]]
        fake_client = MagicMock()
        fake_client.embed.return_value = fake_response
        fake_module = MagicMock()
        fake_module.Client.return_value = fake_client
        with patch.dict("sys.modules", {"cohere": fake_module}):
            result = provider.embed_batch(["a", "b"])
        assert result == [[0.1, 0.2], [0.3, 0.4]]
        fake_client.embed.assert_called_once_with(
            texts=["a", "b"], model=provider.model, input_type=provider.input_type
        )

    def test_embed_batch_raises_when_package_missing(self):
        provider = CohereEmbeddingProvider(api_key="key")
        with patch.dict("sys.modules", {"cohere": None}):
            with pytest.raises(EmbeddingError, match="cohere package not installed"):
                provider.embed_batch(["a"])

    def test_embed_batch_wraps_client_errors(self):
        provider = CohereEmbeddingProvider(api_key="key")
        fake_module = MagicMock()
        fake_module.Client.side_effect = RuntimeError("boom")
        with patch.dict("sys.modules", {"cohere": fake_module}):
            with pytest.raises(EmbeddingError, match="Cohere embed_batch failed"):
                provider.embed_batch(["a"])
