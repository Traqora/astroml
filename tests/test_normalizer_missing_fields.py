"""Explicit handling of missing required and optional operation fields (#1148)."""

from datetime import datetime, timezone

import pytest

from astroml.ingestion.normalizer import normalize_operation, normalize_path_payment_hops
from astroml.utils.exceptions import IngestionError

REQUIRED_FIELDS = ("type", "source_account", "created_at", "transaction_hash")


@pytest.fixture()
def payment_json():
    return {
        "id": "123",
        "type": "payment",
        "source_account": "G_SENDER",
        "to": "G_RECEIVER",
        "amount": "100.5",
        "asset_type": "native",
        "created_at": "2024-01-15T12:30:00Z",
        "transaction_hash": "a_hash",
    }


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_missing_required_field_raises_descriptive_error(payment_json, field):
    payload = dict(payment_json)
    payload.pop(field)

    with pytest.raises(IngestionError) as excinfo:
        normalize_operation(payload)

    assert field in str(excinfo.value)
    assert excinfo.value.context["field"] == field


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_blank_required_field_is_rejected(payment_json, field):
    payload = {**payment_json, field: "   "}

    with pytest.raises(IngestionError):
        normalize_operation(payload)


def test_optional_fields_are_normalized_explicitly(payment_json):
    payload = dict(payment_json)
    payload.pop("id")  # optional natural key
    payload.pop("to")  # optional destination
    payload.pop("amount")  # optional amount

    record = normalize_operation(payload)

    assert record.ledger_sequence is None
    assert record.operation_id is None
    assert record.receiver is None
    assert record.amount is None
    assert record.timestamp == datetime(2024, 1, 15, 12, 30, tzinfo=timezone.utc)


def test_missing_asset_metadata_falls_back_to_unknown(payment_json):
    payload = dict(payment_json)
    payload.pop("asset_type")

    assert normalize_operation(payload).asset == "UNKNOWN"


def test_path_payment_validation_precedes_hop_extraction():
    # A path payment without source_account used to raise KeyError inside the
    # hop extractor; it must now be a typed IngestionError.
    payload = {
        "type": "path_payment_strict_send",
        "created_at": "2024-01-15T12:30:00Z",
        "transaction_hash": "a_hash",
    }

    with pytest.raises(IngestionError) as excinfo:
        normalize_path_payment_hops(payload)
    assert excinfo.value.context["field"] == "source_account"


def test_empty_payload_reports_type_first(payment_json):
    with pytest.raises(IngestionError) as excinfo:
        normalize_operation({})
    assert excinfo.value.context["field"] == "type"
