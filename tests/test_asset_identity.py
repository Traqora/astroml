"""Tests for consistent asset identity normalization (issue #1146)."""

import pytest

from astroml.ingestion.normalizer import normalize_operation, normalize_path_payment_hops
from astroml.ingestion.parsers import (
    extract_asset_string,
    extract_path_payment_hops,
    normalize_asset_identity,
)
from astroml.utils.exceptions import IngestionError

ISSUER_A = "G" + "A" * 55
ISSUER_B = "G" + "B" * 55
LOWERCASE_BODY_ISSUER = "G" + "abcde" * 11  # 56 chars, lower-case base32 body


def _payment(**overrides):
    payload = {
        "id": "53919970611201",
        "type": "payment",
        "source_account": "G_SENDER",
        "to": "G_RECEIVER",
        "amount": "10.0",
        "asset_type": "credit_alphanum4",
        "asset_code": "USDC",
        "asset_issuer": ISSUER_A,
        "created_at": "2024-01-15T12:30:00Z",
        "transaction_hash": "a" * 64,
    }
    payload.update(overrides)
    return payload


def test_same_code_with_different_issuers_is_distinct_identity():
    assert normalize_asset_identity("credit_alphanum4", "USDC", ISSUER_A) == f"USDC:{ISSUER_A}"
    assert normalize_asset_identity("credit_alphanum4", "USDC", ISSUER_B) == f"USDC:{ISSUER_B}"
    assert ISSUER_A != ISSUER_B


def test_issuer_is_canonicalised_to_upper_case():
    canonical = normalize_asset_identity("credit_alphanum4", "USDC", LOWERCASE_BODY_ISSUER)
    assert canonical == f"USDC:{LOWERCASE_BODY_ISSUER.upper()}"
    assert canonical == f"USDC:{'G' + 'ABCDE' * 11}"


def test_native_identity_is_xlm_regardless_of_stray_fields():
    assert normalize_asset_identity("native", "USDC", ISSUER_A) == "XLM"
    assert (
        extract_asset_string(
            {"asset_type": "native", "asset_code": "USDC", "asset_issuer": ISSUER_A}
        )
        == "XLM"
    )


def test_missing_asset_fields_map_to_unknown():
    assert normalize_asset_identity(None, None, None) == "UNKNOWN"
    assert normalize_asset_identity("credit_alphanum4", "", "") == "UNKNOWN"


def test_normalized_payment_uses_code_and_issuer():
    tx = normalize_operation(_payment())
    assert tx.asset == f"USDC:{ISSUER_A}"


def test_prefixed_source_asset_does_not_leak_destination_asset():
    payload = _payment(asset_type="credit_alphanum4", asset_code="USDC", asset_issuer=ISSUER_A)
    # No source_asset_* keys at all: source identity must not inherit the
    # destination's USDC issuer.
    assert extract_asset_string(payload, prefix="source_") == "UNKNOWN"


def test_prefixed_source_asset_uses_prefixed_fields_only():
    payload = _payment(
        source_asset_type="credit_alphanum12",
        source_asset_code="LONGASSET",
        source_asset_issuer=ISSUER_B,
    )
    assert extract_asset_string(payload, prefix="source_") == f"LONGASSET:{ISSUER_B}"


def test_path_payment_hops_keep_distinct_issuer_identity():
    payload = _payment(
        type="path_payment_strict_send",
        asset_type="credit_alphanum4",
        asset_code="USDC",
        asset_issuer=ISSUER_B,
        source_asset_type="native",
        source_amount="10.0",
        destination_amount="9.5",
        amount="9.5",
        path=[
            {
                "asset_type": "credit_alphanum4",
                "asset_code": "USDC",
                "asset_issuer": ISSUER_A,
            },
            {
                "asset_type": "credit_alphanum4",
                "asset_code": "USDC",
                "asset_issuer": ISSUER_B,
            },
        ],
    )

    hops = extract_path_payment_hops(payload)
    assert [hop["asset"] for hop in hops] == [
        "XLM",
        f"USDC:{ISSUER_A}",
        f"USDC:{ISSUER_B}",
    ]

    records = normalize_path_payment_hops(payload)
    assert [record.asset for record in records] == [
        "XLM",
        f"USDC:{ISSUER_A}",
        f"USDC:{ISSUER_B}",
    ]


def test_issued_asset_missing_issuer_is_rejected():
    with pytest.raises(IngestionError, match="missing an asset issuer"):
        normalize_asset_identity("credit_alphanum4", "USDC", None)

    with pytest.raises(IngestionError, match="missing an asset issuer"):
        normalize_operation(_payment(asset_issuer=None))


def test_issuer_without_code_is_rejected():
    with pytest.raises(IngestionError, match="no asset code"):
        normalize_asset_identity("credit_alphanum4", None, ISSUER_A)


def test_malformed_asset_issuer_is_rejected():
    with pytest.raises(IngestionError, match="asset issuer"):
        normalize_asset_identity("credit_alphanum4", "USDC", "not-a-real-issuer")
