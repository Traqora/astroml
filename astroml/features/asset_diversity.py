"""Compute asset diversity metrics for blockchain accounts.

This module provides utilities for calculating the unique asset count and the
Shannon entropy of the asset interaction distribution for each account.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema_validation import V1_ACCOUNT_FEATURE_COLUMNS, V1_ACCOUNT_FEATURE_SCHEMA, validate_dataframe

V1_UNIQUE_ASSET_COUNT_FEATURE = "unique_asset_count"
V1_ASSET_ENTROPY_FEATURE = "asset_entropy"
V1_ASSET_DIVERSITY_FEATURE_NAMES = (V1_UNIQUE_ASSET_COUNT_FEATURE, V1_ASSET_ENTROPY_FEATURE)


def compute_asset_diversity(asset_counts: pd.Series) -> dict[str, int | float]:
    """Compute unique asset count and Shannon entropy from an asset counts series.

    Args:
        asset_counts: Series where index is the asset name and value is the interaction count.

    Returns:
        Dictionary containing 'unique_asset_count' and 'asset_entropy'.

    Examples:
        >>> counts = pd.Series({"XLM": 10, "USDC": 5, "BTC": 5})
        >>> metrics = compute_asset_diversity(counts)
        >>> metrics["unique_asset_count"]
        3
        >>> metrics["asset_entropy"] # log2(20/10) * 0.5 + log2(20/5) * 0.25 * 2
        1.5
    """
    total_interactions = asset_counts.sum()
    unique_assets = len(asset_counts[asset_counts > 0])

    if total_interactions == 0 or unique_assets == 0:
        return {"unique_asset_count": 0, "asset_entropy": 0.0}

    # Calculate probabilities
    probabilities = asset_counts / total_interactions

    # Filter out 0 probabilities for log2 calculation
    probabilities = probabilities[probabilities > 0]

    # Calculate Shannon entropy: -sum(p * log2(p))
    entropy = -np.sum(probabilities * np.log2(probabilities))

    return {"unique_asset_count": unique_assets, "asset_entropy": float(entropy)}


def _validate_transactions(
    df: pd.DataFrame, account_col: str, asset_col: str
) -> None:
    """Validate required columns for the normalized-asset-identifier input."""
    required_cols = [account_col, asset_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        missing = ", ".join(f"'{col}'" for col in missing_cols)
        raise ValueError(f"DataFrame missing required columns: {missing}")

    if df[account_col].isna().any():
        raise ValueError(f"Column '{account_col}' contains null values")

    if df[asset_col].isna().any():
        raise ValueError(f"Column '{asset_col}' contains null values")


def compute_asset_diversity_features(
    df: pd.DataFrame,
    account_col: str = "account_id",
    asset_col: str = "asset",
    *,
    snapshot_time: str | pd.Timestamp | None = None,
    known_accounts: list | pd.Series | set | None = None,
) -> pd.DataFrame:
    """Compute per-account asset diversity features from normalized asset identifiers.

    This is the v1 feature-computation entry point: it groups a transaction
    DataFrame by account, counts interactions per normalized asset identifier
    (e.g. ``'native'`` or ``'CODE:ISSUER'`` as produced by the ingestion
    normalizer), and emits two v1-schema feature rows per account:
    ``unique_asset_count`` and ``asset_entropy``.

    Args:
        df: Transaction DataFrame containing at least ``account_col`` and
            ``asset_col``.
        account_col: Name of the account identifier column.
        asset_col: Name of the normalized asset identifier column.
        snapshot_time: Timestamp recorded on every emitted feature row.
            Defaults to the current UTC time, matching a point-in-time
            computation where no transaction timestamp column is required
            (diversity is computed over the full account history passed in,
            not a trailing window).
        known_accounts: Optional explicit set of account identifiers that the
            caller expects features for, independent of whether they appear
            in ``df``. Accounts with no observed transactions (#1168) are
            then included in the output with ``unique_asset_count = 0.0``
            and ``asset_entropy = 0.0`` rather than being silently omitted.
            Accounts present in ``df`` are unaffected by this parameter.
            When omitted (the default), accounts absent from ``df`` are not
            present in the result at all, matching
            :func:`astroml.features.frequency.compute_transaction_frequency`.

    Returns:
        A DataFrame with columns ``account_id``, ``feature_name``,
        ``feature_value``, and ``timestamp`` (the v1 account feature schema).
        Accounts with no rows in ``df`` and not listed in ``known_accounts``
        are absent from the result; an empty input with no ``known_accounts``
        returns an empty, correctly typed DataFrame.

    Raises:
        ValueError: If required columns are missing or contain nulls, or if
            a non-empty result does not match the v1 account feature schema.

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     "account_id": ["a1", "a1", "a2"],
        ...     "asset": ["native", "USDC:GISSUER", "native"],
        ... })
        >>> result = compute_asset_diversity_features(df, snapshot_time="2024-01-01")
        >>> sorted(result["feature_name"].unique())
        ['asset_entropy', 'unique_asset_count']
        >>> float(result.loc[
        ...     (result["account_id"] == "a2") & (result["feature_name"] == "unique_asset_count"),
        ...     "feature_value",
        ... ].iloc[0])
        1.0

        An account with no observed transactions can be included explicitly
        via ``known_accounts``, rather than being silently omitted (#1168):

        >>> result = compute_asset_diversity_features(
        ...     df, snapshot_time="2024-01-01", known_accounts=["a1", "a2", "a3"]
        ... )
        >>> float(result.loc[
        ...     (result["account_id"] == "a3") & (result["feature_name"] == "asset_entropy"),
        ...     "feature_value",
        ... ].iloc[0])
        0.0
    """
    _validate_transactions(df, account_col=account_col, asset_col=asset_col)
    cutoff = pd.Timestamp(snapshot_time) if snapshot_time is not None else pd.Timestamp.utcnow()

    observed_accounts: set = set(df[account_col].unique()) if not df.empty else set()
    missing_accounts: set = set()
    if known_accounts is not None:
        missing_accounts = set(known_accounts) - observed_accounts

    rows = []
    for account_value, account_df in df.groupby(account_col, sort=True):
        asset_counts = account_df[asset_col].value_counts()
        metrics = compute_asset_diversity(asset_counts)
        for feature_name in V1_ASSET_DIVERSITY_FEATURE_NAMES:
            rows.append(
                {
                    "account_id": account_value,
                    "feature_name": feature_name,
                    "feature_value": float(metrics[feature_name]),
                    "timestamp": cutoff,
                }
            )

    for account_value in sorted(missing_accounts, key=str):
        for feature_name in V1_ASSET_DIVERSITY_FEATURE_NAMES:
            rows.append(
                {
                    "account_id": account_value,
                    "feature_name": feature_name,
                    "feature_value": 0.0,
                    "timestamp": cutoff,
                }
            )

    result = pd.DataFrame(rows, columns=list(V1_ACCOUNT_FEATURE_COLUMNS))
    result["account_id"] = result["account_id"].astype(str)
    result["feature_name"] = result["feature_name"].astype(str)
    result["feature_value"] = result["feature_value"].astype(float)
    result["timestamp"] = pd.to_datetime(result["timestamp"])

    if not result.empty:
        validation = validate_dataframe(result, V1_ACCOUNT_FEATURE_SCHEMA)
        if not validation.is_valid:
            raise ValueError(f"computed features do not match v1 schema: {validation.summary()}")

    return result
