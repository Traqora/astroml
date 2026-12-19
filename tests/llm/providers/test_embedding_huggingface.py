"""Tests for the HuggingFace embedding provider.

Resolves #1381: Validates configuration defaults, header construction,
availability checks, and embed/embed_batch behaviour (including response
shape handling and error paths) using mocks for ``requests`` so no network
access is required.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from astroml.llm.providers.embedding_base import EmbeddingError
from astroml.llm.providers.embedding_huggingface import HuggingFaceEmbeddingProvider


class TestHuggingFaceEmbeddingProviderInit:
    """Unit tests for provider construction and configuration."""

    def test_defaults(self, monkeypatch):
        monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
        provider = HuggingFaceEmbeddingProvider()
        assert provider.name == "huggingface"
        assert provider.model == "sentence-transformers/all-MiniLM-L6-v2"
        assert provider.output_dim == 384
        assert provider.api_key == ""
        assert provider._url.endswith(provider.model)

    def test_api_key_from_argument_overrides_env(self, monkeypatch):
        monkeypatch.setenv("HUGGINGFACE_API_KEY", "env-key")
        provider = HuggingFaceEmbeddingProvider(api_key="explicit-key")
        assert provider.api_key == "explicit-key"

    def test_api_key_falls_back_to_env(self, monkeypatch):
        monkeypatch.setenv("HUGGINGFACE_API_KEY", "env-key")
        provider = HuggingFaceEmbeddingProvider()
        assert provider.api_key == "env-key"

    @pytest.mark.parametrize(
        "model,expected_dim",
        [
            ("sentence-transformers/all-MiniLM-L6-v2", 384),
            ("sentence-transformers/all-mpnet-base-v2", 768),
            ("BAAI/bge-large-en", 1024),
            ("BAAI/bge-base-en", 768),
            ("some-unknown-model", 768),
        ],
    )
    def test_output_dim_by_model(self, model, expected_dim):
        provider = HuggingFaceEmbeddingProvider(model=model)
        assert provider.output_dim == expected_dim


class TestHuggingFaceEmbeddingProviderHeaders:
    """Tests for _headers()."""

    def test_headers_without_api_key(self):
        provider = HuggingFaceEmbeddingProvider(api_key="")
        headers = provider._headers()
        assert headers == {"Content-Type": "application/json"}

    def test_headers_with_api_key(self):
        provider = HuggingFaceEmbeddingProvider(api_key="secret")
        headers = provider._headers()
        assert headers["Authorization"] == "Bearer secret"


class TestHuggingFaceEmbeddingProviderAvailability:
    """Tests for is_available()."""

    def test_available_when_requests_importable(self):
        provider = HuggingFaceEmbeddingProvider()
        with patch.dict("sys.modules", {"requests": MagicMock()}):
            assert provider.is_available() is True

    def test_unavailable_when_requests_missing(self):
        provider = HuggingFaceEmbeddingProvider()
        with patch.dict("sys.modules", {"requests": None}):
            assert provider.is_available() is False


class TestHuggingFaceEmbeddingProviderEmbed:
    """Tests for embed()."""

    def _fake_requests(self, json_data, status_ok=True):
        fake_resp = MagicMock()
        fake_resp.json.return_value = json_data
        if not status_ok:
            fake_resp.raise_for_status.side_effect = RuntimeError("HTTP error")
        fake_requests = MagicMock()
        fake_requests.post.return_value = fake_resp
        return fake_requests

    def test_embed_returns_vector_for_nested_list_response(self):
        provider = HuggingFaceEmbeddingProvider()
        fake_requests = self._fake_requests([[0.1, 0.2, 0.3]])
        with patch.dict("sys.modules", {"requests": fake_requests}):
            result = provider.embed("hello world")
        assert result == [0.1, 0.2, 0.3]

    def test_embed_returns_vector_for_flat_list_response(self):
        provider = HuggingFaceEmbeddingProvider()
        fake_requests = self._fake_requests([0.1, 0.2, 0.3])
        with patch.dict("sys.modules", {"requests": fake_requests}):
            result = provider.embed("hello world")
        assert result == [0.1, 0.2, 0.3]

    def test_embed_raises_on_unexpected_response_shape(self):
        provider = HuggingFaceEmbeddingProvider()
        fake_requests = self._fake_requests({"unexpected": "shape"})
        with patch.dict("sys.modules", {"requests": fake_requests}):
            with pytest.raises(EmbeddingError, match="Unexpected HuggingFace response shape"):
                provider.embed("hello world")

    def test_embed_raises_when_requests_missing(self):
        provider = HuggingFaceEmbeddingProvider()
        with patch.dict("sys.modules", {"requests": None}):
            with pytest.raises(EmbeddingError, match="requests package not installed"):
                provider.embed("hello")

    def test_embed_wraps_http_errors(self):
        provider = HuggingFaceEmbeddingProvider()
        fake_requests = self._fake_requests([[0.1]], status_ok=False)
        with patch.dict("sys.modules", {"requests": fake_requests}):
            with pytest.raises(EmbeddingError, match="HuggingFace embed failed"):
                provider.embed("hello")


class TestHuggingFaceEmbeddingProviderEmbedBatch:
    """Tests for embed_batch()."""

    def test_embed_batch_empty_list_returns_empty(self):
        provider = HuggingFaceEmbeddingProvider()
        assert provider.embed_batch([]) == []

    def test_embed_batch_returns_vectors_in_order(self):
        provider = HuggingFaceEmbeddingProvider()
        fake_resp = MagicMock()
        fake_resp.json.return_value = [[0.1, 0.2], [0.3, 0.4]]
        fake_requests = MagicMock()
        fake_requests.post.return_value = fake_resp
        with patch.dict("sys.modules", {"requests": fake_requests}):
            result = provider.embed_batch(["a", "b"])
        assert result == [[0.1, 0.2], [0.3, 0.4]]

    def test_embed_batch_raises_on_unexpected_response_shape(self):
        provider = HuggingFaceEmbeddingProvider()
        fake_resp = MagicMock()
        fake_resp.json.return_value = {"unexpected": "shape"}
        fake_requests = MagicMock()
        fake_requests.post.return_value = fake_resp
        with patch.dict("sys.modules", {"requests": fake_requests}):
            with pytest.raises(EmbeddingError, match="Unexpected HuggingFace batch response shape"):
                provider.embed_batch(["a"])

    def test_embed_batch_raises_when_requests_missing(self):
        provider = HuggingFaceEmbeddingProvider()
        with patch.dict("sys.modules", {"requests": None}):
            with pytest.raises(EmbeddingError, match="requests package not installed"):
                provider.embed_batch(["a"])
