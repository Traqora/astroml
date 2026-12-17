"""Pins the documented v1 behaviour for unsupported operation types."""

import pytest

from astroml.ingestion.normalizer import normalize_operation
from astroml.utils.exceptions import IngestionError


def _op(op_type: str, **extra):
    return {
        "id": "123",
        "type": op_type,
        "source_account": "G_SENDER",
        "created_at": "2024-01-15T12:30:00Z",
        "transaction_hash": "a_hash",
        **extra,
    }


@pytest.mark.parametrize("op_type", ["manage_data", "bump_sequence", "set_options", "change_trust"])
def test_unsupported_operation_is_kept_without_transfer_fields(op_type):
    tx = normalize_operation(_op(op_type))
    assert tx.sender == "G_SENDER"
    assert tx.receiver is None
    assert tx.amount is None
    assert tx.asset == "UNKNOWN"


def test_malformed_asset_still_fails_for_unsupported_type():
    with pytest.raises(IngestionError):
        normalize_operation(_op("change_trust", asset_code="bad code!", asset_issuer="G" + "A" * 55))
