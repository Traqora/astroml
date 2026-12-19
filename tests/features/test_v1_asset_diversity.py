"""Focused tests for astroml.features.asset_diversity.compute_asset_diversity_features (#1167, #1168)."""

import pandas as pd
import pytest

from astroml.features import compute_asset_diversity_features
from astroml.features.asset_diversity import V1_ASSET_DIVERSITY_FEATURE_NAMES
from astroml.features.schema_validation import (
    V1_ACCOUNT_FEATURE_COLUMNS,
    V1_ACCOUNT_FEATURE_SCHEMA,
    validate_dataframe,
)


def _transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "account_id": ["a1", "a1", "a1", "a2", "a2"],
            "asset": ["native", "native", "USDC:GISSUER", "native", "USDC:GISSUER"],
        }
    )


def test_emits_both_feature_names_per_account_and_matches_v1_schema():
    result = compute_asset_diversity_features(_transactions(), snapshot_time="2024-01-01")

    assert list(result.columns) == list(V1_ACCOUNT_FEATURE_COLUMNS)
    assert set(result["account_id"].unique()) == {"a1", "a2"}
    assert set(result["feature_name"].unique()) == set(V1_ASSET_DIVERSITY_FEATURE_NAMES)
    assert validate_dataframe(result, V1_ACCOUNT_FEATURE_SCHEMA).is_valid


def test_unique_asset_count_reflects_distinct_normalized_assets():
    result = compute_asset_diversity_features(_transactions(), snapshot_time="2024-01-01")

    a1_count = result.loc[
        (result["account_id"] == "a1") & (result["feature_name"] == "unique_asset_count"),
        "feature_value",
    ].iloc[0]
    a2_count = result.loc[
        (result["account_id"] == "a2") & (result["feature_name"] == "unique_asset_count"),
        "feature_value",
    ].iloc[0]

    assert a1_count == 2.0  # native + USDC
    assert a2_count == 2.0  # native + USDC


def test_single_asset_account_has_zero_entropy():
    df = pd.DataFrame({"account_id": ["a1", "a1"], "asset": ["native", "native"]})
    result = compute_asset_diversity_features(df, snapshot_time="2024-01-01")

    entropy = result.loc[result["feature_name"] == "asset_entropy", "feature_value"].iloc[0]
    assert entropy == 0.0


def test_evenly_split_assets_have_max_entropy_for_two_classes():
    df = pd.DataFrame({"account_id": ["a1", "a1"], "asset": ["native", "USDC:GISSUER"]})
    result = compute_asset_diversity_features(df, snapshot_time="2024-01-01")

    entropy = result.loc[result["feature_name"] == "asset_entropy", "feature_value"].iloc[0]
    assert entropy == pytest.approx(1.0)


def test_empty_dataframe_returns_empty_result_with_correct_columns():
    df = pd.DataFrame({"account_id": [], "asset": []})
    result = compute_asset_diversity_features(df, snapshot_time="2024-01-01")

    assert result.empty
    assert list(result.columns) == list(V1_ACCOUNT_FEATURE_COLUMNS)


def test_custom_column_names_are_supported():
    df = pd.DataFrame({"acct": ["a1", "a1"], "normalized_asset": ["native", "native"]})
    result = compute_asset_diversity_features(
        df, account_col="acct", asset_col="normalized_asset", snapshot_time="2024-01-01"
    )
    assert result["account_id"].unique().tolist() == ["a1"]


def test_missing_required_column_raises_value_error():
    df = pd.DataFrame({"account_id": ["a1"]})
    with pytest.raises(ValueError, match="missing required columns"):
        compute_asset_diversity_features(df, snapshot_time="2024-01-01")


def test_null_account_id_raises_value_error():
    df = pd.DataFrame({"account_id": ["a1", None], "asset": ["native", "native"]})
    with pytest.raises(ValueError, match="contains null values"):
        compute_asset_diversity_features(df, snapshot_time="2024-01-01")


def test_null_asset_raises_value_error():
    df = pd.DataFrame({"account_id": ["a1", "a1"], "asset": ["native", None]})
    with pytest.raises(ValueError, match="contains null values"):
        compute_asset_diversity_features(df, snapshot_time="2024-01-01")


def test_default_snapshot_time_is_used_when_not_provided():
    df = pd.DataFrame({"account_id": ["a1"], "asset": ["native"]})
    before = pd.Timestamp.utcnow().tz_localize(None)
    result = compute_asset_diversity_features(df)
    after = pd.Timestamp.utcnow().tz_localize(None)

    timestamp = result["timestamp"].iloc[0]
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    assert before <= timestamp <= after


def test_result_is_deterministic_regardless_of_input_order():
    df = _transactions()
    shuffled = df.iloc[::-1].reset_index(drop=True)

    first = compute_asset_diversity_features(df, snapshot_time="2024-01-01")
    second = compute_asset_diversity_features(shuffled, snapshot_time="2024-01-01")

    pd.testing.assert_frame_equal(
        first.sort_values(["account_id", "feature_name"]).reset_index(drop=True),
        second.sort_values(["account_id", "feature_name"]).reset_index(drop=True),
    )


class TestNoObservedTransactions:
    """#1168: accounts with no observed transactions."""

    def test_omitted_by_default_when_absent_from_input(self):
        result = compute_asset_diversity_features(_transactions(), snapshot_time="2024-01-01")
        assert "a3" not in result["account_id"].tolist()

    def test_known_accounts_includes_accounts_with_no_transactions(self):
        result = compute_asset_diversity_features(
            _transactions(), snapshot_time="2024-01-01", known_accounts=["a1", "a2", "a3"]
        )
        assert "a3" in result["account_id"].tolist()

    def test_missing_account_gets_zero_valued_rows_for_both_features(self):
        result = compute_asset_diversity_features(
            _transactions(), snapshot_time="2024-01-01", known_accounts=["a1", "a2", "a3"]
        )
        a3_rows = result[result["account_id"] == "a3"]
        assert set(a3_rows["feature_name"]) == set(V1_ASSET_DIVERSITY_FEATURE_NAMES)
        assert (a3_rows["feature_value"] == 0.0).all()

    def test_known_accounts_result_still_matches_v1_schema(self):
        result = compute_asset_diversity_features(
            _transactions(), snapshot_time="2024-01-01", known_accounts=["a1", "a2", "a3"]
        )
        assert validate_dataframe(result, V1_ACCOUNT_FEATURE_SCHEMA).is_valid

    def test_known_accounts_already_observed_are_not_duplicated(self):
        # a1 and a2 both appear in _transactions(); no extra zero-valued rows
        # should be added for accounts that already have real data.
        with_known = compute_asset_diversity_features(
            _transactions(), snapshot_time="2024-01-01", known_accounts=["a1", "a2"]
        )
        without_known = compute_asset_diversity_features(_transactions(), snapshot_time="2024-01-01")
        pd.testing.assert_frame_equal(
            with_known.sort_values(["account_id", "feature_name"]).reset_index(drop=True),
            without_known.sort_values(["account_id", "feature_name"]).reset_index(drop=True),
        )

    def test_known_accounts_on_entirely_empty_input(self):
        df = pd.DataFrame({"account_id": [], "asset": []})
        result = compute_asset_diversity_features(
            df, snapshot_time="2024-01-01", known_accounts=["a1", "a2"]
        )
        assert sorted(result["account_id"].unique()) == ["a1", "a2"]
        assert (result["feature_value"] == 0.0).all()

    def test_empty_known_accounts_behaves_like_default(self):
        with_empty_known = compute_asset_diversity_features(
            _transactions(), snapshot_time="2024-01-01", known_accounts=[]
        )
        without_known = compute_asset_diversity_features(_transactions(), snapshot_time="2024-01-01")
        pd.testing.assert_frame_equal(
            with_empty_known.sort_values(["account_id", "feature_name"]).reset_index(drop=True),
            without_known.sort_values(["account_id", "feature_name"]).reset_index(drop=True),
        )
