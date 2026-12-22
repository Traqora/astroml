"""Focused tests for astroml.llm.providers.embedding_base (#1379)."""

from __future__ import annotations

import pytest

from astroml.llm.providers.embedding_base import EmbeddingError, EmbeddingProvider


class _StubProvider(EmbeddingProvider):
    """Minimal concrete provider used to exercise the base class contract."""

    name = "stub"
    output_dim = 3

    def embed(self, text: str) -> list[float]:
        if not text:
            raise EmbeddingError("cannot embed empty text")
        return [1.0, 2.0, 3.0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


class _UnavailableProvider(_StubProvider):
    name = "unavailable"

    def is_available(self) -> bool:
        return False


def test_cannot_instantiate_abstract_base_directly() -> None:
    with pytest.raises(TypeError):
        EmbeddingProvider()  # type: ignore[abstract]


def test_default_name_and_output_dim_on_base_class() -> None:
    assert EmbeddingProvider.name == "base"
    assert EmbeddingProvider.output_dim == 0


def test_embed_returns_vector_of_declared_output_dim() -> None:
    provider = _StubProvider()
    result = provider.embed("hello world")
    assert len(result) == provider.output_dim
    assert result == [1.0, 2.0, 3.0]


def test_embed_raises_embedding_error_on_invalid_input() -> None:
    provider = _StubProvider()
    with pytest.raises(EmbeddingError):
        provider.embed("")


def test_embed_batch_preserves_order_and_count() -> None:
    provider = _StubProvider()
    texts = ["a", "b", "c"]
    results = provider.embed_batch(texts)
    assert len(results) == len(texts)
    for vector in results:
        assert len(vector) == provider.output_dim


def test_embed_batch_propagates_error_from_embed() -> None:
    provider = _StubProvider()
    with pytest.raises(EmbeddingError):
        provider.embed_batch(["valid", ""])


def test_is_available_defaults_to_true() -> None:
    provider = _StubProvider()
    assert provider.is_available() is True


def test_is_available_can_be_overridden() -> None:
    provider = _UnavailableProvider()
    assert provider.is_available() is False


def test_repr_includes_name_and_dim() -> None:
    provider = _StubProvider()
    assert repr(provider) == "_StubProvider(name='stub', dim=3)"


def test_embedding_error_is_a_runtime_error() -> None:
    assert issubclass(EmbeddingError, RuntimeError)
    error = EmbeddingError("boom")
    assert str(error) == "boom"
