"""Tests for the local TF-IDF embedding provider.

Resolves #1382: Validates tokenisation, vocabulary growth and capping,
TF-IDF encoding (including normalisation and the empty-text edge case),
and the embed/embed_batch/current_dim public contract. This provider has
no external dependencies, so no mocking is required.
"""

from __future__ import annotations

import math

import pytest

from astroml.llm.providers.embedding_local import LocalEmbeddingProvider


class TestLocalEmbeddingProviderInit:
    """Unit tests for provider construction and configuration."""

    def test_defaults(self):
        provider = LocalEmbeddingProvider()
        assert provider.name == "local"
        assert provider.max_vocab == 4096
        assert provider.current_dim == 1

    def test_custom_max_vocab(self):
        provider = LocalEmbeddingProvider(max_vocab=2)
        assert provider.max_vocab == 2


class TestLocalEmbeddingProviderAvailability:
    """Tests for is_available()."""

    def test_always_available(self):
        provider = LocalEmbeddingProvider()
        assert provider.is_available() is True


class TestLocalEmbeddingProviderTokenise:
    """Tests for _tokenise()."""

    def test_lowercases_and_splits_on_non_alphanumerics(self):
        provider = LocalEmbeddingProvider()
        assert provider._tokenise("Hello, World! 123") == ["hello", "world", "123"]

    def test_empty_string_yields_no_tokens(self):
        provider = LocalEmbeddingProvider()
        assert provider._tokenise("") == []

    def test_punctuation_only_yields_no_tokens(self):
        provider = LocalEmbeddingProvider()
        assert provider._tokenise("!!! ??? ...") == []


class TestLocalEmbeddingProviderEmbed:
    """Tests for embed()."""

    def test_embed_returns_list_of_floats(self):
        provider = LocalEmbeddingProvider()
        result = provider.embed("hello world")
        assert isinstance(result, list)
        assert all(isinstance(v, float) for v in result)

    def test_embed_empty_text_returns_zero_vector(self):
        provider = LocalEmbeddingProvider()
        result = provider.embed("")
        assert result == [0.0]

    def test_embed_grows_vocabulary(self):
        provider = LocalEmbeddingProvider()
        provider.embed("alpha beta")
        assert provider.current_dim == 2
        provider.embed("gamma")
        assert provider.current_dim == 3

    def test_embed_is_unit_normalised(self):
        provider = LocalEmbeddingProvider()
        result = provider.embed("alpha beta gamma")
        norm = math.sqrt(sum(v * v for v in result))
        assert norm == pytest.approx(1.0, abs=1e-5)

    def test_embed_repeated_token_increases_relative_weight(self):
        provider = LocalEmbeddingProvider()
        result = provider.embed("alpha alpha beta")
        alpha_idx = provider._vocab["alpha"]
        beta_idx = provider._vocab["beta"]
        # "alpha" appears twice as often as "beta" in the same document, so
        # even after unit normalisation its weight should be strictly larger.
        assert result[alpha_idx] > result[beta_idx]

    def test_vocabulary_capped_at_max_vocab(self):
        provider = LocalEmbeddingProvider(max_vocab=2)
        provider.embed("alpha beta gamma delta")
        assert provider.current_dim == 2

    def test_tokens_beyond_cap_are_ignored_not_errored(self):
        provider = LocalEmbeddingProvider(max_vocab=1)
        result = provider.embed("alpha beta")
        assert isinstance(result, list)
        assert len(result) == 1


class TestLocalEmbeddingProviderEmbedBatch:
    """Tests for embed_batch()."""

    def test_embed_batch_empty_list_returns_empty(self):
        provider = LocalEmbeddingProvider()
        assert provider.embed_batch([]) == []

    def test_embed_batch_returns_one_vector_per_text(self):
        provider = LocalEmbeddingProvider()
        result = provider.embed_batch(["alpha", "beta", "gamma"])
        assert len(result) == 3
        assert all(isinstance(v, list) for v in result)

    def test_embed_batch_shares_vocabulary_across_texts(self):
        provider = LocalEmbeddingProvider()
        provider.embed_batch(["alpha", "beta"])
        # Each text's vector is sized to the vocabulary at the time it was
        # encoded, but both tokens should end up registered in the shared
        # vocabulary by the end of the batch.
        assert set(provider._vocab) == {"alpha", "beta"}
        assert provider.current_dim == 2
