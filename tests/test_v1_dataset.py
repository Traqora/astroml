"""Tests for astroml.training.v1_dataset."""

from dataclasses import dataclass

import pytest

from astroml.training.temporal_split import GraphSplitResult
from astroml.training.v1_dataset import DATASET_SCHEMA_VERSION, V1Dataset


@dataclass(frozen=True)
class FakeEdge:
    src: str
    dst: str
    timestamp: int


def _make_edges(n: int = 10) -> list:
    return [FakeEdge(src=f"a{i}", dst=f"b{i}", timestamp=i) for i in range(n)]


class TestFromEdges:
    def test_ratio_split_produces_expected_sizes(self):
        ds = V1Dataset.from_edges("demo", _make_edges(10), train_ratio=0.8)
        assert len(ds.train_edges) == 8
        assert len(ds.test_edges) == 2
        assert ds.schema_version == DATASET_SCHEMA_VERSION

    def test_cutoff_split(self):
        ds = V1Dataset.from_edges("demo", _make_edges(10), cutoff=5)
        assert all(e.timestamp < 5 for e in ds.train_edges)
        assert all(e.timestamp >= 5 for e in ds.test_edges)
        assert ds.cutoff == 5

    def test_metadata_is_preserved(self):
        ds = V1Dataset.from_edges(
            "demo", _make_edges(10), train_ratio=0.8, metadata={"source": "unit-test"}
        )
        assert ds.metadata == {"source": "unit-test"}

    def test_default_metadata_is_empty_dict_not_shared(self):
        ds1 = V1Dataset.from_edges("demo1", _make_edges(4), train_ratio=0.5)
        ds2 = V1Dataset.from_edges("demo2", _make_edges(4), train_ratio=0.5)
        ds1.metadata["x"] = 1
        assert ds2.metadata == {}

    def test_no_leakage_train_strictly_before_test(self):
        ds = V1Dataset.from_edges("demo", _make_edges(20), train_ratio=0.6)
        max_train_ts = max(e.timestamp for e in ds.train_edges)
        min_test_ts = min(e.timestamp for e in ds.test_edges)
        assert max_train_ts < min_test_ts


class TestFromSplitResult:
    def test_wraps_existing_split_result(self):
        result = GraphSplitResult(
            train_edges=_make_edges(5), test_edges=_make_edges(3), cutoff=5
        )
        ds = V1Dataset.from_split_result("demo", result)
        assert ds.train_edges == result.train_edges
        assert ds.test_edges == result.test_edges
        assert ds.cutoff == 5

    def test_from_split_result_copies_lists_not_aliases(self):
        train = _make_edges(2)
        result = GraphSplitResult(train_edges=train, test_edges=[], cutoff=0)
        ds = V1Dataset.from_split_result("demo", result)
        train.append(FakeEdge(src="x", dst="y", timestamp=99))
        assert len(ds.train_edges) == 2


class TestDescribe:
    def test_describe_returns_expected_shape(self):
        ds = V1Dataset.from_edges("demo", _make_edges(10), train_ratio=0.7)
        summary = ds.describe()
        assert summary["name"] == "demo"
        assert summary["schema_version"] == "v1"
        assert summary["train_size"] == 7
        assert summary["test_size"] == 3
        assert summary["cutoff"] == ds.cutoff
        assert summary["metadata"] == {}

    def test_describe_metadata_is_a_copy(self):
        ds = V1Dataset.from_edges(
            "demo", _make_edges(4), train_ratio=0.5, metadata={"k": "v"}
        )
        summary = ds.describe()
        summary["metadata"]["k"] = "mutated"
        assert ds.metadata == {"k": "v"}


class TestIsEmpty:
    def test_is_empty_false_when_both_splits_nonempty(self):
        ds = V1Dataset.from_edges("demo", _make_edges(10), train_ratio=0.8)
        assert ds.is_empty() is False

    def test_is_empty_true_when_test_split_empty(self):
        result = GraphSplitResult(train_edges=_make_edges(5), test_edges=[], cutoff=5)
        ds = V1Dataset.from_split_result("demo", result)
        assert ds.is_empty() is True

    def test_is_empty_true_when_train_split_empty(self):
        result = GraphSplitResult(train_edges=[], test_edges=_make_edges(5), cutoff=0)
        ds = V1Dataset.from_split_result("demo", result)
        assert ds.is_empty() is True


class TestImmutability:
    def test_dataset_is_frozen(self):
        ds = V1Dataset.from_edges("demo", _make_edges(4), train_ratio=0.5)
        with pytest.raises(Exception):
            ds.name = "renamed"
