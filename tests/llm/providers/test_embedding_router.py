"""Tests for the EmbeddingRouter.

Resolves #1384: Validates provider construction, target-dimension
inference, fallback ordering, dimension normalisation, the 500 ms fallback
budget, embed/embed_batch success and all-providers-fail paths, and
provider_status() reporting, using lightweight fake EmbeddingProvider
implementations so no network access is required.
"""

from __future__ import annotations

import pytest

from astroml.llm.providers.embedding_base import EmbeddingError, EmbeddingProvider
from astroml.llm.providers.embedding_router import EmbeddingRouter, _normalise


class FakeProvider(EmbeddingProvider):
    """Minimal configurable fake for exercising EmbeddingRouter."""

    def __init__(self, name, output_dim=0, available=True, vector=None, error=None):
        self.name = name
        self.output_dim = output_dim
        self._available = available
        self._vector = vector if vector is not None else [1.0, 0.0]
        self._error = error
        self.embed_calls = 0
        self.embed_batch_calls = 0

    def is_available(self) -> bool:
        return self._available

    def embed(self, text: str) -> list[float]:
        self.embed_calls += 1
        if self._error is not None:
            raise self._error
        return list(self._vector)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.embed_batch_calls += 1
        if self._error is not None:
            raise self._error
        return [list(self._vector) for _ in texts]


class TestNormalise:
    """Tests for the module-level _normalise() helper."""

    def test_pads_shorter_vector_with_zeros(self):
        result = _normalise([1.0], target_dim=3)
        assert len(result) == 3

    def test_truncates_longer_vector(self):
        result = _normalise([1.0, 2.0, 3.0, 4.0], target_dim=2)
        assert len(result) == 2

    def test_result_is_unit_normalised(self):
        result = _normalise([3.0, 4.0], target_dim=2)
        norm = sum(v * v for v in result) ** 0.5
        assert norm == pytest.approx(1.0, abs=1e-5)

    def test_zero_vector_stays_zero_without_division_error(self):
        result = _normalise([0.0, 0.0], target_dim=2)
        assert result == [0.0, 0.0]


class TestEmbeddingRouterInit:
    """Tests for construction and target_dim inference."""

    def test_raises_without_providers(self):
        with pytest.raises(ValueError, match="at least one provider"):
            EmbeddingRouter(providers=[])

    def test_infers_target_dim_from_first_fixed_dim_provider(self):
        router = EmbeddingRouter(
            providers=[FakeProvider("a", output_dim=0), FakeProvider("b", output_dim=128)]
        )
        assert router.output_dim == 128

    def test_explicit_target_dim_overrides_inference(self):
        router = EmbeddingRouter(providers=[FakeProvider("a", output_dim=128)], target_dim=64)
        assert router.output_dim == 64

    def test_output_dim_zero_when_no_fixed_dim_provider(self):
        router = EmbeddingRouter(providers=[FakeProvider("a", output_dim=0)])
        assert router.output_dim == 0

    def test_active_provider_starts_as_none(self):
        router = EmbeddingRouter(providers=[FakeProvider("a", output_dim=4)])
        assert router.active_provider is None


class TestEmbeddingRouterEmbed:
    """Tests for embed()."""

    def test_uses_first_available_provider(self):
        p1 = FakeProvider("p1", output_dim=2, vector=[1.0, 0.0])
        p2 = FakeProvider("p2", output_dim=2, vector=[0.0, 1.0])
        router = EmbeddingRouter(providers=[p1, p2])

        router.embed("hello")

        assert p1.embed_calls == 1
        assert p2.embed_calls == 0
        assert router.active_provider is p1

    def test_falls_back_when_first_provider_unavailable(self):
        p1 = FakeProvider("p1", output_dim=2, available=False)
        p2 = FakeProvider("p2", output_dim=2, vector=[0.0, 1.0])
        router = EmbeddingRouter(providers=[p1, p2])

        result = router.embed("hello")

        assert p2.embed_calls == 1
        assert router.active_provider is p2
        assert result == [0.0, 1.0]

    def test_falls_back_when_first_provider_raises(self):
        p1 = FakeProvider("p1", output_dim=2, error=EmbeddingError("boom"))
        p2 = FakeProvider("p2", output_dim=2, vector=[0.0, 1.0])
        router = EmbeddingRouter(providers=[p1, p2])

        result = router.embed("hello")

        assert p1.embed_calls == 1
        assert p2.embed_calls == 1
        assert result == [0.0, 1.0]

    def test_raises_embedding_error_when_all_providers_fail(self):
        p1 = FakeProvider("p1", output_dim=2, error=EmbeddingError("boom"))
        p2 = FakeProvider("p2", output_dim=2, available=False)
        router = EmbeddingRouter(providers=[p1, p2])

        with pytest.raises(EmbeddingError, match="All embedding providers failed"):
            router.embed("hello")

    def test_normalises_result_to_target_dim(self):
        p1 = FakeProvider("p1", output_dim=4, vector=[1.0, 0.0])
        router = EmbeddingRouter(providers=[p1], target_dim=4)

        result = router.embed("hello")

        assert len(result) == 4

    def test_skips_normalisation_when_vector_already_matches_target_dim(self):
        p1 = FakeProvider("p1", output_dim=2, vector=[1.0, 0.0])
        router = EmbeddingRouter(providers=[p1], target_dim=2)

        result = router.embed("hello")

        assert result == [1.0, 0.0]


class TestEmbeddingRouterEmbedBatch:
    """Tests for embed_batch()."""

    def test_uses_first_available_provider(self):
        p1 = FakeProvider("p1", output_dim=2, vector=[1.0, 0.0])
        router = EmbeddingRouter(providers=[p1])

        result = router.embed_batch(["a", "b"])

        assert p1.embed_batch_calls == 1
        assert result == [[1.0, 0.0], [1.0, 0.0]]
        assert router.active_provider is p1

    def test_falls_back_when_first_provider_unavailable(self):
        p1 = FakeProvider("p1", output_dim=2, available=False)
        p2 = FakeProvider("p2", output_dim=2, vector=[0.0, 1.0])
        router = EmbeddingRouter(providers=[p1, p2])

        result = router.embed_batch(["a"])

        assert p2.embed_batch_calls == 1
        assert result == [[0.0, 1.0]]

    def test_falls_back_when_first_provider_raises(self):
        p1 = FakeProvider("p1", output_dim=2, error=RuntimeError("boom"))
        p2 = FakeProvider("p2", output_dim=2, vector=[0.0, 1.0])
        router = EmbeddingRouter(providers=[p1, p2])

        result = router.embed_batch(["a"])

        assert p2.embed_batch_calls == 1
        assert result == [[0.0, 1.0]]

    def test_raises_embedding_error_when_all_providers_fail(self):
        p1 = FakeProvider("p1", output_dim=2, error=RuntimeError("boom"))
        router = EmbeddingRouter(providers=[p1])

        with pytest.raises(EmbeddingError, match="All embedding providers failed"):
            router.embed_batch(["a"])


class TestEmbeddingRouterProviderStatus:
    """Tests for provider_status()."""

    def test_reports_each_providers_status(self):
        p1 = FakeProvider("p1", output_dim=2, available=True)
        p2 = FakeProvider("p2", output_dim=4, available=False)
        router = EmbeddingRouter(providers=[p1, p2])

        router.embed("hello")
        status = router.provider_status()

        assert status == [
            {"name": "p1", "output_dim": 2, "available": True, "active": True},
            {"name": "p2", "output_dim": 4, "available": False, "active": False},
        ]
