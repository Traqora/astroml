"""Focused tests for FeatureStore/FeatureStorage.health_check() (#1183)."""

from __future__ import annotations

import shutil

import pytest

from astroml.features.feature_store import FeatureStorage, FeatureStore


@pytest.fixture()
def store(tmp_path):
    return FeatureStore(storage_path=tmp_path / "feature_store")


class TestFeatureStorageHealthCheck:
    def test_healthy_storage_reports_healthy(self, tmp_path) -> None:
        storage = FeatureStorage(tmp_path / "storage")
        result = storage.health_check()

        assert result["status"] == "healthy"
        assert result["checks"]["database"]["status"] == "healthy"
        assert result["checks"]["data_directory"]["status"] == "healthy"

    def test_missing_data_directory_reports_unhealthy(self, tmp_path) -> None:
        import shutil

        storage = FeatureStorage(tmp_path / "storage")
        shutil.rmtree(storage.data_path)

        result = storage.health_check()

        assert result["status"] == "unhealthy"
        assert result["checks"]["data_directory"]["status"] == "unhealthy"
        assert "error" in result["checks"]["data_directory"]

    def test_unreachable_database_reports_unhealthy_without_raising(
        self, tmp_path
    ) -> None:
        storage = FeatureStorage(tmp_path / "storage")
        # Corrupt the database file so sqlite3 fails to read it, simulating
        # an unreachable/corrupted metadata store.
        storage.db_path.write_bytes(b"not a sqlite database")

        result = storage.health_check()

        assert result["status"] == "unhealthy"
        assert result["checks"]["database"]["status"] == "unhealthy"
        assert "error" in result["checks"]["database"]


class TestFeatureStoreHealthCheck:
    def test_healthy_store_reports_healthy(self, store: FeatureStore) -> None:
        result = store.health_check()

        assert result["status"] == "healthy"
        assert result["checks"]["database"]["status"] == "healthy"
        assert result["checks"]["data_directory"]["status"] == "healthy"
        assert result["checks"]["online_store"]["status"] == "healthy"
        assert result["checks"]["offline_store"]["status"] == "healthy"

    def test_includes_cache_stats(self, store: FeatureStore) -> None:
        result = store.health_check()
        assert "cache" in result
        assert "hit_rate" in result["cache"]
        assert "cached_features" in result["cache"]

    def test_unhealthy_storage_propagates_to_overall_status(
        self, store: FeatureStore
    ) -> None:
        store.storage.db_path.write_bytes(b"corrupted")

        result = store.health_check()

        assert result["status"] == "unhealthy"
        assert result["checks"]["database"]["status"] == "unhealthy"

    def test_offline_store_missing_directory_reports_unhealthy(
        self, store: FeatureStore
    ) -> None:
        import shutil

        shutil.rmtree(store.offline_store.storage_path)

        result = store.health_check()

        assert result["checks"]["offline_store"]["status"] == "unhealthy"

    def test_health_check_never_raises_even_with_multiple_failures(
        self, store: FeatureStore
    ) -> None:
        import shutil

        store.storage.db_path.write_bytes(b"corrupted")
        shutil.rmtree(store.storage.data_path)
        shutil.rmtree(store.offline_store.storage_path)

        # Should not raise despite every backend being broken.
        result = store.health_check()
        assert result["status"] == "unhealthy"
