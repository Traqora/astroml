"""Golden tests for the v1 feature set (#1173).

The fixture under ``golden/v1_feature_set`` pins the output of the v1 account
features (transaction frequency and asset diversity) for one fixed input. A
change to either computation shows up here as a diff against the reviewed
``expected_features.csv``. Update that file only in the same PR as the change
that justifies it.

The input contains a transaction after the snapshot time. The test applies the
point-in-time filter the way a caller must: diversity has no window of its own,
so only history up to the snapshot may be passed in.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from astroml.features import compute_asset_diversity_features, compute_transaction_frequency
from astroml.features.schema_validation import (
    V1_ACCOUNT_FEATURE_COLUMNS,
    V1_ACCOUNT_FEATURE_SCHEMA,
    validate_dataframe,
)

GOLDEN_DIR = Path(__file__).parent / "golden" / "v1_feature_set"
SNAPSHOT = pd.Timestamp("2024-01-08 23:59:59")
WINDOW = "7d"
KNOWN_ACCOUNTS = ["a1", "a2", "a3"]


def _compute_v1_features(as_strings: bool = True) -> pd.DataFrame:
    tx = pd.read_csv(GOLDEN_DIR / "transactions.csv", parse_dates=["timestamp"])
    history = tx[tx["timestamp"] <= SNAPSHOT]

    frequency = compute_transaction_frequency(tx, WINDOW, snapshot_time=SNAPSHOT)
    diversity = compute_asset_diversity_features(
        history[["account_id", "asset"]],
        snapshot_time=SNAPSHOT,
        known_accounts=KNOWN_ACCOUNTS,
    )
    out = pd.concat([frequency, diversity], ignore_index=True)
    out = out.sort_values(["account_id", "feature_name"]).reset_index(drop=True)
    out["feature_value"] = (out["feature_value"] + 0.0).round(6)
    if as_strings:
        out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return out


@pytest.fixture(scope="module")
def computed() -> pd.DataFrame:
    return _compute_v1_features()


@pytest.fixture(scope="module")
def expected() -> pd.DataFrame:
    return pd.read_csv(GOLDEN_DIR / "expected_features.csv")


def test_output_matches_the_reviewed_golden_file(computed, expected):
    pd.testing.assert_frame_equal(computed, expected, check_exact=False, atol=1e-6, rtol=0)


def test_golden_output_matches_the_v1_account_schema():
    typed = _compute_v1_features(as_strings=False)
    assert list(typed.columns) == list(V1_ACCOUNT_FEATURE_COLUMNS)
    assert validate_dataframe(typed, V1_ACCOUNT_FEATURE_SCHEMA).is_valid


def test_golden_input_contains_a_future_transaction_that_must_not_leak():
    tx = pd.read_csv(GOLDEN_DIR / "transactions.csv", parse_dates=["timestamp"])
    assert (tx["timestamp"] > SNAPSHOT).any(), "fixture lost its future row"


def test_golden_values_match_hand_computed_expectations(computed):
    values = {(r.account_id, r.feature_name): r.feature_value for r in computed.itertuples()}
    # a1: 2 transactions in the 7d window (Jan 5, Jan 8); 2/7.
    assert values[("a1", "transaction_frequency")] == pytest.approx(2 / 7, abs=1e-6)
    # a1 holds native and USDC: 2 vs 1 interactions, entropy 0.9183 bits.
    assert values[("a1", "unique_asset_count")] == 2.0
    assert values[("a1", "asset_entropy")] == pytest.approx(0.918296, abs=1e-6)
    # a2's USDC transaction is after the snapshot, so only one asset is visible.
    assert values[("a2", "unique_asset_count")] == 1.0
    assert values[("a2", "asset_entropy")] == 0.0
    # a3 has no history by the snapshot but is listed via known_accounts (#1168).
    assert values[("a3", "unique_asset_count")] == 0.0
    assert ("a3", "transaction_frequency") not in values
