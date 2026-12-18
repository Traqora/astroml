"""Feature definitions persisted alongside computed values (#1175)."""

from __future__ import annotations

import pandas as pd
import pytest

from astroml.features.feature_store import (
    FeatureDefinition,
    FeatureStorage,
    FeatureStore,
    FeatureType,
)


def _definition(name: str = "score", version: int = 1) -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        description=f"{name} v{version}",
        feature_type=FeatureType.NUMERIC,
        version=version,
        tags=["risk"],
        owner="team-x",
    )


def _values(*scores: float) -> pd.DataFrame:
    return pd.DataFrame({"value": list(scores)}, index=[f"acct_{i}" for i in range(len(scores))])


@pytest.fixture
def store(tmp_path) -> FeatureStore:
    return FeatureStore(tmp_path / "feature_store", enable_parallel=False)


def test_store_feature_writes_definition_sidecar_next_to_values(store):
    store.storage.store_feature_definition(_definition())
    store.store_feature("score", _values(1.0, 2.0), validate_schema=False)

    sidecar = store.storage.read_feature_sidecar("score_v1")
    assert sidecar is not None
    assert sidecar["definition"]["name"] == "score"
    assert sidecar["definition"]["version"] == 1
    assert sidecar["definition"]["tags"] == ["risk"]
    assert sidecar["row_count"] == 2
    assert (store.storage.data_path / "score_v1.definition.json").exists()


def test_definition_can_be_recovered_after_the_metadata_database_is_lost(tmp_path):
    path = tmp_path / "feature_store"
    store = FeatureStore(path, enable_parallel=False)
    store.storage.store_feature_definition(_definition())
    store.store_feature("score", _values(1.0), validate_schema=False)

    (path / "feature_store.db").unlink()
    fresh = FeatureStorage(path)

    assert fresh.get_feature_definition("score_v1") is None  # SQLite row is gone
    recovered = fresh.read_feature_definition_from_values("score_v1")
    assert recovered is not None
    assert recovered.name == "score"
    assert recovered.version == 1
    assert recovered.owner == "team-x"
    assert recovered.feature_type is FeatureType.NUMERIC


def test_caller_metadata_is_persisted_in_the_sidecar(store):
    store.store_feature(
        "score", _values(1.0), metadata={"source": "ingest-v3"}, validate_schema=False
    )

    assert store.storage.read_feature_sidecar("score_v1")["metadata"] == {"source": "ingest-v3"}


def test_metadata_is_not_attached_to_the_callers_frame(store):
    values = _values(1.0)
    store.store_feature("score", values, metadata={"source": "x"}, validate_schema=False)

    assert values.attrs == {}


def test_rewrite_replaces_the_sidecar(store):
    store.store_feature("score", _values(1.0), metadata={"run": 1}, validate_schema=False)
    store.store_feature("score", _values(2.0, 3.0), metadata={"run": 2}, validate_schema=False)

    sidecar = store.storage.read_feature_sidecar("score_v1")
    assert sidecar["metadata"] == {"run": 2}
    assert sidecar["row_count"] == 2


def test_legacy_write_without_definition_keeps_values_readable(store):
    store.storage.store_feature_definition(_definition())
    store.storage.store_feature_values("score_v1", _values(4.0))

    assert store.storage.read_feature_sidecar("score_v1")["definition"] is None
    assert store.storage.read_feature_definition_from_values("score_v1") is None
    assert store.get_feature("score")["value"].tolist() == [4.0]


def test_sidecar_is_not_mistaken_for_a_values_file(store):
    store.store_feature("score", _values(1.0), validate_schema=False)

    assert [p.name for p in store.storage.data_path.glob("*.parquet")] == ["score_v1.parquet"]
