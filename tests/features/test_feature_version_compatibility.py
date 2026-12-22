"""Tests pinning the v1 feature version compatibility rules.

Each test maps to a rule in ``docs/FEATURE_VERSION_COMPATIBILITY.md``. If one of
these fails, either the store's behaviour changed (update the doc and these
tests in the same PR) or a regression slipped in.
"""

from __future__ import annotations

import pandas as pd
import pytest

from astroml.features import online_store as online_store_module
from astroml.features.feature_store import (
    FeatureDefinition,
    FeatureStore,
    FeatureType,
)
from astroml.features.online_store import InMemoryOnlineStore


def _definition(name: str, version: int) -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        description=f"{name} v{version}",
        feature_type=FeatureType.NUMERIC,
        version=version,
    )


def _values(*scores: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"value": list(scores)},
        index=[f"acct_{i}" for i in range(len(scores))],
    )


@pytest.fixture
def store(tmp_path) -> FeatureStore:
    return FeatureStore(tmp_path / "feature_store", enable_parallel=False)


# --------------------------------------------------------------------------- #
# Rule 1: identity is `<name>_v<version>`, version >= 1                        #
# --------------------------------------------------------------------------- #


def test_feature_id_combines_name_and_version():
    assert _definition("tx_velocity", 1).feature_id == "tx_velocity_v1"
    assert _definition("tx_velocity", 3).feature_id == "tx_velocity_v3"


@pytest.mark.parametrize("bad_version", [0, -1])
def test_versions_below_one_are_rejected(bad_version):
    with pytest.raises(ValueError, match="version must be at least 1"):
        _definition("tx_velocity", bad_version)


# --------------------------------------------------------------------------- #
# Rule 2: versions are isolated; reads never fall back to another version     #
# --------------------------------------------------------------------------- #


def test_each_version_reads_only_its_own_values(store):
    store.storage.store_feature_definition(_definition("score", 1))
    store.storage.store_feature_definition(_definition("score", 2))
    store.storage.store_feature_values("score_v1", _values(1.0, 2.0))
    store.storage.store_feature_values("score_v2", _values(10.0, 20.0, 30.0))

    v1 = store.get_feature("score_v1", use_cache=False)
    v2 = store.get_feature("score_v2", use_cache=False)

    assert v1["value"].tolist() == [1.0, 2.0]
    assert v2["value"].tolist() == [10.0, 20.0, 30.0]


def test_registered_version_without_values_does_not_fall_back(store):
    store.storage.store_feature_definition(_definition("score", 1))
    store.storage.store_feature_definition(_definition("score", 2))
    store.storage.store_feature_values("score_v1", _values(1.0))

    assert store.get_feature("score_v2", use_cache=False) is None


def test_unregistered_version_returns_none(store):
    store.storage.store_feature_definition(_definition("score", 1))
    store.storage.store_feature_values("score_v1", _values(1.0))

    assert store.get_feature("score_v7", use_cache=False) is None


# --------------------------------------------------------------------------- #
# Rule 3: a bare name resolves to v1, never to "latest"                       #
# --------------------------------------------------------------------------- #


def test_bare_name_reads_v1_even_when_newer_versions_exist(store):
    store.storage.store_feature_definition(_definition("score", 1))
    store.storage.store_feature_definition(_definition("score", 2))
    store.storage.store_feature_values("score_v1", _values(1.0))
    store.storage.store_feature_values("score_v2", _values(2.0))

    assert store.get_feature("score", use_cache=False)["value"].tolist() == [1.0]


def test_bare_name_write_targets_v1(store):
    store.storage.store_feature_definition(_definition("score", 1))
    store.storage.store_feature_definition(_definition("score", 2))

    store.store_feature("score", _values(5.0), validate_schema=False)

    assert store.storage.get_feature_values("score_v1")["value"].tolist() == [5.0]
    assert store.storage.get_feature_values("score_v2") is None


# --------------------------------------------------------------------------- #
# Rule 4: writes to a non-v1 version need a registered definition             #
# --------------------------------------------------------------------------- #


def test_write_to_registered_version_uses_full_feature_id(store):
    store.storage.store_feature_definition(_definition("score", 2))

    store.store_feature("score_v2", _values(9.0), validate_schema=False, auto_register=False)

    assert store.storage.get_feature_values("score_v2")["value"].tolist() == [9.0]


def test_write_to_unregistered_version_fails_without_auto_register(store):
    store.storage.store_feature_definition(_definition("score", 1))

    with pytest.raises(ValueError, match="not found"):
        store.store_feature("score_v2", _values(9.0), validate_schema=False, auto_register=False)

    assert store.storage.get_feature_definition("score_v2_v1") is None


def test_auto_register_turns_an_unregistered_version_into_a_new_feature(store):
    """Documented pitfall: `score_v2` becomes a separate feature, `score_v2_v1`."""
    store.storage.store_feature_definition(_definition("score", 1))

    store.store_feature("score_v2", _values(9.0), validate_schema=False)

    assert store.storage.get_feature_definition("score_v2") is None
    assert store.storage.get_feature_definition("score_v2_v1") is not None
    assert store.storage.get_feature_values("score_v2_v1")["value"].tolist() == [9.0]


# --------------------------------------------------------------------------- #
# Rule 5: a write replaces the version's values and invalidates the cache     #
# --------------------------------------------------------------------------- #


def test_rewrite_replaces_values_and_is_visible_to_cached_reads(store):
    store.storage.store_feature_definition(_definition("score", 1))
    store.store_feature("score", _values(1.0, 2.0), validate_schema=False)

    first = store.get_feature("score")  # populates the cache
    store.store_feature("score", _values(7.0), validate_schema=False)
    second = store.get_feature("score")

    assert first["value"].tolist() == [1.0, 2.0]
    assert second["value"].tolist() == [7.0]


# --------------------------------------------------------------------------- #
# Source snapshot lineage for every stored feature batch                       #
# --------------------------------------------------------------------------- #


def test_store_feature_records_source_snapshot(store):
    store.store_feature(
        "score",
        _values(1.0),
        validate_schema=False,
        source_snapshot="snapshot-2024-01-08",
    )

    batches = store.storage.get_feature_batches("score_v1")

    assert len(batches) == 1
    assert batches[0]["source_snapshot"] == "snapshot-2024-01-08"
    assert batches[0]["row_count"] == 1
    assert store.storage.get_feature_source_snapshot("score_v1") == "snapshot-2024-01-08"


def test_store_feature_rejects_empty_source_snapshot(store):
    with pytest.raises(ValueError, match="source_snapshot must not be empty"):
        store.store_feature(
            "score",
            _values(1.0),
            validate_schema=False,
            source_snapshot="",
        )

    assert store.storage.get_feature_batches("score_v1") == []


# --------------------------------------------------------------------------- #
# Rule 6: online values expire after their TTL                                 #
# --------------------------------------------------------------------------- #


def test_online_values_are_served_until_ttl_then_dropped(monkeypatch):
    clock = {"now": 1_000.0}
    monkeypatch.setattr(online_store_module.time, "time", lambda: clock["now"])
    online = InMemoryOnlineStore(default_ttl_seconds=60)
    frame = pd.DataFrame({"entity_id": ["acct_0"], "score_v1": [0.5]})

    online.write_online_features(frame, timestamp_col=None, ttl_seconds=30)

    clock["now"] += 29
    assert online.get_online_features(["acct_0"], ["score_v1"]) == {"acct_0": {"score_v1": 0.5}}

    clock["now"] += 2
    assert online.get_online_features(["acct_0"], ["score_v1"]) == {"acct_0": {}}


def test_online_ttl_of_zero_never_expires(monkeypatch):
    clock = {"now": 1_000.0}
    monkeypatch.setattr(online_store_module.time, "time", lambda: clock["now"])
    online = InMemoryOnlineStore()
    frame = pd.DataFrame({"entity_id": ["acct_0"], "score_v1": [0.5]})

    online.write_online_features(frame, timestamp_col=None, ttl_seconds=0)
    clock["now"] += 10 * 365 * 24 * 3600

    assert online.get_online_features(["acct_0"], ["score_v1"]) == {"acct_0": {"score_v1": 0.5}}


# --------------------------------------------------------------------------- #
# Section 5: storage format and write semantics                                #
# --------------------------------------------------------------------------- #


def test_values_are_stored_as_parquet_at_the_documented_path(store):
    store.storage.store_feature_definition(_definition("score", 1))
    store.store_feature("score", _values(1.0, 2.0), validate_schema=False)

    path = store.storage.data_path / "score_v1.parquet"
    assert path.exists()
    stored = pd.read_parquet(path)
    # Index is the entity ID, and it survives the round trip.
    assert list(stored.index) == ["acct_0", "acct_1"]


def test_a_write_does_not_touch_other_versions(store):
    store.storage.store_feature_definition(_definition("score", 1))
    store.storage.store_feature_definition(_definition("score", 2))
    store.store_feature("score", _values(1.0), validate_schema=False)
    store.store_feature("score_v2", _values(9.0), validate_schema=False, auto_register=False)

    assert store.get_feature("score_v1")["value"].tolist() == [1.0]
    assert store.get_feature("score_v2")["value"].tolist() == [9.0]


def test_schema_issues_are_warnings_and_the_write_still_happens(store):
    """Pins current behaviour: every FEATURE_VALUE_SCHEMA issue is a warning.

    The returned ``ValidationResult`` stays valid, so callers must read
    ``issues`` themselves. Blocking invalid writes would be a behaviour change.
    """
    store.storage.store_feature_definition(_definition("score", 1))
    empty = pd.DataFrame({"value": []}, index=pd.Index([], name="entity_id"))

    result = store.store_feature("score", empty, validate_schema=True)

    assert result.is_valid
    assert any("minimum 1 required" in i.message for i in result.issues)
    assert (store.storage.data_path / "score_v1.parquet").exists()


def test_dry_run_validates_without_writing(store):
    store.storage.store_feature_definition(_definition("score", 1))

    store.store_feature("score", _values(1.0), dry_run=True, validate_schema=False)

    assert not (store.storage.data_path / "score_v1.parquet").exists()
    assert store.get_feature("score") is None


# --------------------------------------------------------------------------- #
# Section 6: freshness across instances                                        #
# --------------------------------------------------------------------------- #


def test_another_instance_may_serve_stale_values_until_cache_is_cleared(tmp_path):
    path = tmp_path / "feature_store"
    writer = FeatureStore(path, enable_parallel=False)
    reader = FeatureStore(path, enable_parallel=False)
    writer.storage.store_feature_definition(_definition("score", 1))
    writer.store_feature("score", _values(1.0), validate_schema=False)
    assert reader.get_feature("score")["value"].tolist() == [1.0]  # reader caches

    writer.store_feature("score", _values(5.0), validate_schema=False)

    assert reader.get_feature("score")["value"].tolist() == [1.0]  # documented staleness
    reader.clear_cache()
    assert reader.get_feature("score")["value"].tolist() == [5.0]


def test_point_in_time_argument_is_accepted_but_ignored(store):
    from datetime import datetime

    store.storage.store_feature_definition(_definition("score", 1))
    store.store_feature("score", _values(3.0), validate_schema=False)

    early = store.get_feature("score", timestamp=datetime(1990, 1, 1))
    assert early["value"].tolist() == [3.0]
