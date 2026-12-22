"""Tests for the explicit v1 normalized field contract (issue #1144)."""

from datetime import datetime, timezone

import pytest

from astroml.db.schema import NormalizedTransaction
from astroml.ingestion.normalizer import (
    ACCOUNT_FIELDS,
    NORMALIZED_FIELD_NAMES,
    TRANSACTION_FIELDS,
    normalize_operation,
    validate_normalized_record,
)
from astroml.utils.exceptions import IngestionError


def _payment(**overrides):
    payload = {
        "id": "53919970611201",
        "type": "payment",
        "source_account": "G_SENDER",
        "to": "G_RECEIVER",
        "amount": "10.5",
        "asset_type": "native",
        "created_at": "2024-01-15T12:30:00Z",
        "transaction_hash": "a" * 64,
    }
    payload.update(overrides)
    return payload


def test_account_and_transaction_fields_are_explicit():
    assert [spec.name for spec in ACCOUNT_FIELDS] == ["sender", "receiver"]
    assert [spec.name for spec in TRANSACTION_FIELDS] == [
        "transaction_hash",
        "ledger_sequence",
        "operation_id",
        "hop_index",
        "asset",
        "amount",
        "timestamp",
    ]
    assert set(NORMALIZED_FIELD_NAMES) <= {
        column.name for column in NormalizedTransaction.__table__.columns
    }


def test_normalized_payment_satisfies_the_contract():
    record = normalize_operation(_payment())

    values = validate_normalized_record(record)

    assert set(values) == set(NORMALIZED_FIELD_NAMES)
    assert values["sender"] == "G_SENDER"
    assert values["receiver"] == "G_RECEIVER"
    assert values["asset"] == "XLM"
    assert values["amount"] == 10.5
    assert values["ledger_sequence"] == 12554
    assert values["operation_id"] == 53919970611201
    assert values["hop_index"] == 0
    assert values["timestamp"] == datetime(2024, 1, 15, 12, 30, tzinfo=timezone.utc)


def test_contract_accepts_a_mapping_with_nullable_optional_fields():
    values = validate_normalized_record(
        {
            "transaction_hash": "hash",
            "ledger_sequence": None,
            "operation_id": None,
            "hop_index": 0,
            "sender": "G_SENDER",
            "receiver": None,
            "asset": "UNKNOWN",
            "amount": None,
            "timestamp": datetime(2024, 1, 15, tzinfo=timezone.utc),
        }
    )

    assert values["receiver"] is None
    assert values["amount"] is None


def test_contract_rejects_invalid_record_fields_collectively():
    record = {
        "transaction_hash": "hash",
        "ledger_sequence": -1,
        "operation_id": 1,
        "hop_index": 0,
        "sender": "   ",
        "receiver": None,
        "asset": "XLM",
        "amount": float("nan"),
        "timestamp": datetime(2024, 1, 15),  # naive timestamp is not allowed
    }

    with pytest.raises(IngestionError) as excinfo:
        validate_normalized_record(record)

    errors = excinfo.value.context["errors"]
    assert set(errors) == {"sender", "ledger_sequence", "amount", "timestamp"}
    assert "sender" in str(excinfo.value)


def test_contract_reports_missing_required_fields():
    with pytest.raises(IngestionError) as excinfo:
        validate_normalized_record({"sender": "G_SENDER"})

    errors = excinfo.value.context["errors"]
    assert "transaction_hash" in errors
    assert errors["transaction_hash"] == "missing required field"


def test_normalizer_rejects_blank_sender_via_contract():
    with pytest.raises(IngestionError, match="sender"):
        normalize_operation(_payment(source_account=""))
