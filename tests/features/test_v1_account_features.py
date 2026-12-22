import pandas as pd
import pytest

from astroml.features import (
    compute_incoming_outgoing_transaction_counts,
    compute_transaction_frequency,
)
from astroml.features import compute_transaction_frequency
from astroml.features.feature_store import FeatureDefinition, FeatureStore, FeatureType
from astroml.features.schema_validation import (
    V1_ACCOUNT_FEATURE_COLUMNS,
    V1_ACCOUNT_FEATURE_SCHEMA,
    validate_dataframe,
)


def _transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "account_id": ["a1", "a1", "a1", "a2"],
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 12:00:00",
                    "2024-01-05 12:00:00",
                    "2024-01-08 12:00:00",
                    "2024-01-09 12:00:00",
                ]
            ),
        }
    )


def _transfers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_account": ["a1", "a2", "a1", "a3"],
            "destination_account": ["a2", "a3", "a1", "a1"],
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 12:00:00",
                    "2024-01-05 12:00:00",
                    "2024-01-08 12:00:00",
                    "2024-01-09 12:00:00",
                ]
            ),
        }
    )


def test_frequency_uses_configured_window_and_v1_schema():
    result = compute_transaction_frequency(
        _transactions(), "7d", snapshot_time="2024-01-08 23:59:59"
    )

    assert list(result.columns) == list(V1_ACCOUNT_FEATURE_COLUMNS)
    assert result["account_id"].tolist() == ["a1"]
    assert result["feature_name"].tolist() == ["transaction_frequency"]
    assert result["feature_value"].iloc[0] == pytest.approx(2.0 / 7.0)
    assert result["timestamp"].iloc[0] == pd.Timestamp("2024-01-08 23:59:59")
    assert validate_dataframe(result, V1_ACCOUNT_FEATURE_SCHEMA).is_valid


def test_frequency_is_deterministic_and_ignores_future_transactions():
    df = _transactions()
    snapshot_time = "2024-01-08 23:59:59"

    first = compute_transaction_frequency(df, window_days=7, as_of=snapshot_time)
    shuffled = df.iloc[::-1].reset_index(drop=True)
    second = compute_transaction_frequency(shuffled, window_days=7, as_of=snapshot_time)

    pd.testing.assert_frame_equal(first, second)
    assert "a2" not in first["account_id"].tolist()


def test_invalid_window_raises_value_error():
    with pytest.raises(ValueError, match="positive duration"):
        compute_transaction_frequency(_transactions(), "0d", snapshot_time="2024-01-08")

    with pytest.raises(ValueError, match="invalid window"):
        compute_transaction_frequency(_transactions(), "7x", snapshot_time="2024-01-08")


def test_conflicting_window_aliases_raise_value_error():
    with pytest.raises(ValueError, match="either window or window_days"):
        compute_transaction_frequency(
            _transactions(), "7d", window_days=7, snapshot_time="2024-01-08"
        )


def test_v1_schema_rejects_null_feature_value():
    result = compute_transaction_frequency(_transactions(), "7d", snapshot_time="2024-01-08")
    invalid = result.copy()
    invalid.loc[0, "feature_value"] = None

    validation = validate_dataframe(invalid, "v1_account_feature")

    assert not validation.is_valid
    assert any(issue.column == "feature_value" for issue in validation.errors)


def test_directional_counts_are_point_in_time_safe_and_count_self_transfers():
    result = compute_incoming_outgoing_transaction_counts(
        _transfers(), "7d", snapshot_time="2024-01-08 12:00:00"
    )

    assert list(result.columns) == list(V1_ACCOUNT_FEATURE_COLUMNS)
    assert result[["account_id", "feature_name", "feature_value"]].values.tolist() == [
        ["a1", "incoming_transaction_count", 1.0],
        ["a1", "outgoing_transaction_count", 2.0],
        ["a2", "incoming_transaction_count", 1.0],
        ["a2", "outgoing_transaction_count", 1.0],
        ["a3", "incoming_transaction_count", 1.0],
        ["a3", "outgoing_transaction_count", 0.0],
    ]
    assert result["timestamp"].eq(pd.Timestamp("2024-01-08 12:00:00")).all()
    assert validate_dataframe(result, V1_ACCOUNT_FEATURE_SCHEMA).is_valid


def test_directional_counts_are_deterministic_for_shuffled_inputs():
    snapshot_time = "2024-01-08 12:00:00"
    first = compute_incoming_outgoing_transaction_counts(_transfers(), snapshot_time=snapshot_time)
    shuffled = compute_incoming_outgoing_transaction_counts(
        _transfers().iloc[::-1].reset_index(drop=True), as_of=snapshot_time
    )

    pd.testing.assert_frame_equal(first, shuffled)


def test_directional_counts_reject_missing_endpoint_and_invalid_window():
    with pytest.raises(ValueError, match="destination_account"):
        compute_incoming_outgoing_transaction_counts(
            _transfers().drop(columns="destination_account"),
            snapshot_time="2024-01-08",
        )

    with pytest.raises(ValueError, match="positive duration"):
        compute_incoming_outgoing_transaction_counts(
            _transfers(), window="0d", snapshot_time="2024-01-08"
        )


def test_directional_counts_empty_input_needs_explicit_snapshot_time():
    empty = _transfers().iloc[0:0]

    result = compute_incoming_outgoing_transaction_counts(empty, snapshot_time="2024-01-08")

    assert result.empty
    assert list(result.columns) == list(V1_ACCOUNT_FEATURE_COLUMNS)
    with pytest.raises(ValueError, match="cannot infer snapshot_time"):
        compute_incoming_outgoing_transaction_counts(empty)
def test_v1_store_rejects_extra_feature_columns(tmp_path):
    store = FeatureStore(tmp_path / "feature_store", enable_parallel=False)
    values = pd.DataFrame(
        {
            "account_id": ["acct_0"],
            "feature_name": ["incoming_transaction_count"],
            "feature_value": [2.0],
            "timestamp": pd.to_datetime(["2024-01-08"]),
            "unexpected": ["bad"],
        }
    )

    result = store.store_feature("account_features", values)

    assert not result.is_valid
    assert any(issue.column == "__columns__" for issue in result.errors)
    assert store.storage.get_feature_values("account_features_v1") is None


def test_v1_store_rejects_null_feature_value(tmp_path):
    store = FeatureStore(tmp_path / "feature_store", enable_parallel=False)
    values = pd.DataFrame(
        {
            "account_id": ["acct_0"],
            "feature_name": ["outgoing_transaction_count"],
            "feature_value": [None],
            "timestamp": pd.to_datetime(["2024-01-08"]),
        }
    )

    result = store.store_feature("account_features", values)

    assert not result.is_valid
    assert any(issue.column == "feature_value" for issue in result.errors)
def test_read_v1_features_by_account_and_snapshot(tmp_path):
    store = FeatureStore(tmp_path / "feature_store", enable_parallel=False)
    store.storage.store_feature_definition(
        FeatureDefinition(
            name="account_features",
            description="V1 account features",
            feature_type=FeatureType.NUMERIC,
            version=1,
        )
    )
    values = pd.DataFrame(
        {
            "account_id": ["a1", "a1", "a2"],
            "feature_name": [
                "incoming_transaction_count",
                "outgoing_transaction_count",
                "incoming_transaction_count",
            ],
            "feature_value": [2.0, 1.0, 3.0],
            "timestamp": pd.to_datetime(["2024-01-08", "2024-01-08", "2024-01-09"]),
        }
    )
    store.storage.store_feature_values("account_features_v1", values)

    result = store.get_features_by_account_snapshot(
        "account_features",
        "a1",
        "2024-01-08",
    )

    assert result is not None
    assert result["account_id"].tolist() == ["a1", "a1"]
    assert result["feature_value"].tolist() == [2.0, 1.0]


def test_read_v1_features_for_unknown_snapshot_returns_empty(tmp_path):
    store = FeatureStore(tmp_path / "feature_store", enable_parallel=False)
    store.storage.store_feature_definition(
        FeatureDefinition(
            name="account_features",
            description="V1 account features",
            feature_type=FeatureType.NUMERIC,
            version=1,
        )
    )
    values = pd.DataFrame(
        {
            "account_id": ["a1"],
            "feature_name": ["incoming_transaction_count"],
            "feature_value": [2.0],
            "timestamp": pd.to_datetime(["2024-01-08"]),
        }
    )
    store.storage.store_feature_values("account_features_v1", values)

    result = store.get_features_by_account_snapshot(
        "account_features",
        "a1",
        "2024-01-09",
    )

    assert result is not None
    assert result.empty
