"""Tests for ArtifactStorageConfig backends and URI building (Issue #1397)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from astroml.storage.config import (
    ArtifactStorageConfig,
    GCSStorageConfig,
    LocalStorageConfig,
    S3StorageConfig,
)


class TestLocalStorageConfig:
    def test_defaults_to_artifacts_directory(self):
        config = LocalStorageConfig()
        assert config.path == "artifacts"

    def test_rejects_empty_path(self):
        with pytest.raises(ValidationError, match="Storage path cannot be empty"):
            LocalStorageConfig(path="")


class TestS3StorageConfig:
    def test_requires_bucket(self):
        with pytest.raises(ValidationError):
            S3StorageConfig()

    def test_defaults_optional_fields_to_none_or_empty_prefix(self):
        config = S3StorageConfig(bucket="my-bucket")
        assert config.prefix == ""
        assert config.aws_access_key_id is None
        assert config.aws_secret_access_key is None
        assert config.region_name is None


class TestGCSStorageConfig:
    def test_requires_bucket(self):
        with pytest.raises(ValidationError):
            GCSStorageConfig()

    def test_defaults_optional_fields_to_none_or_empty_prefix(self):
        config = GCSStorageConfig(bucket="my-bucket")
        assert config.prefix == ""
        assert config.project_id is None
        assert config.credentials_path is None


class TestArtifactStorageConfigDefaults:
    def test_defaults_to_local_backend(self):
        config = ArtifactStorageConfig()
        assert config.backend == "local"
        assert config.local.path == "artifacts"

    def test_rejects_unknown_backend(self):
        with pytest.raises(ValidationError):
            ArtifactStorageConfig(backend="azure")


class TestGetArtifactUri:
    def test_local_backend_returns_absolute_file_uri(self):
        config = ArtifactStorageConfig(backend="local", local=LocalStorageConfig(path="artifacts"))
        uri = config.get_artifact_uri()
        assert uri.startswith("file://")
        assert uri.endswith("artifacts")
        assert ".." not in uri

    def test_s3_backend_without_prefix(self):
        config = ArtifactStorageConfig(backend="s3", s3=S3StorageConfig(bucket="my-bucket"))
        assert config.get_artifact_uri() == "s3://my-bucket"

    def test_s3_backend_with_prefix(self):
        config = ArtifactStorageConfig(
            backend="s3", s3=S3StorageConfig(bucket="my-bucket", prefix="runs/2026")
        )
        assert config.get_artifact_uri() == "s3://my-bucket/runs/2026"

    def test_gcs_backend_without_prefix(self):
        config = ArtifactStorageConfig(backend="gcs", gcs=GCSStorageConfig(bucket="my-bucket"))
        assert config.get_artifact_uri() == "gs://my-bucket"

    def test_gcs_backend_with_prefix(self):
        config = ArtifactStorageConfig(
            backend="gcs", gcs=GCSStorageConfig(bucket="my-bucket", prefix="runs/2026")
        )
        assert config.get_artifact_uri() == "gs://my-bucket/runs/2026"


class TestToDictAndFromDict:
    def test_round_trips_through_dict(self):
        config = ArtifactStorageConfig(
            backend="s3", s3=S3StorageConfig(bucket="my-bucket", prefix="runs")
        )
        data = config.to_dict()
        restored = ArtifactStorageConfig.from_dict(data)
        assert restored.backend == "s3"
        assert restored.s3.bucket == "my-bucket"
        assert restored.s3.prefix == "runs"

    def test_from_dict_applies_defaults_for_missing_keys(self):
        restored = ArtifactStorageConfig.from_dict({"backend": "local"})
        assert restored.local.path == "artifacts"
