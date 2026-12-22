"""Determinism guarantees for the v1 normalizer (issue #1150)."""

import copy
import json
from datetime import datetime, timezone

import pytest

from astroml.ingestion import normalizer
from astroml.ingestion.normalizer import (
    normalize_operation,
    normalize_path_payment_hops,
    snapshot_transaction,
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


def test_identical_input_produces_identical_snapshots_on_every_call():
    payload = _payment()
    expected = snapshot_transaction(normalize_operation(payload))

    for _ in range(5):
        assert snapshot_transaction(normalize_operation(payload)) == expected


def test_input_payload_is_not_mutated():
    payload = _payment()
    original = copy.deepcopy(payload)

    normalize_operation(payload)

    assert payload == original


def test_dict_key_order_does_not_change_output():
    payload = _payment()
    reordered = dict(reversed(list(payload.items())))

    assert snapshot_transaction(normalize_operation(reordered)) == snapshot_transaction(
        normalize_operation(payload)
    )


def test_equivalent_timestamp_offsets_normalize_to_same_utc_instant():
    utc = _payment(created_at="2024-01-15T12:30:00Z")
    offset = _payment(created_at="2024-01-15T14:30:00+02:00")
    naive = _payment(created_at="2024-01-15T12:30:00")

    expected = datetime(2024, 1, 15, 12, 30, tzinfo=timezone.utc)
    for payload in (utc, offset, naive):
        record = normalize_operation(payload)
        assert record.timestamp == expected
        assert snapshot_transaction(record)["timestamp"] == "2024-01-15T12:30:00+00:00"


def test_path_payment_hops_are_deterministic():
    payload = _payment(
        type="path_payment_strict_send",
        source_amount="10.5",
        destination_amount="9.5",
        amount="9.5",
        source_asset_type="native",
        path=[{"asset_type": "native"}],
    )

    first = [snapshot_transaction(r) for r in normalize_path_payment_hops(payload)]
    second = [snapshot_transaction(r) for r in normalize_path_payment_hops(payload)]

    assert first == second
    assert [r["transaction_hash"] for r in first] == ["a" * 64, "a" * 64]


def test_cli_output_is_byte_for_byte_deterministic(tmp_path, capsys):
    src = tmp_path / "ops.json"
    src.write_text(json.dumps([_payment()]))

    assert normalizer.main([str(src)]) == 0
    first = capsys.readouterr().out

    assert normalizer.main([str(src)]) == 0
    second = capsys.readouterr().out

    assert first == second


@pytest.mark.parametrize("bad_amount", ["NaN", "inf", "-inf", "not-a-number"])
def test_non_finite_or_invalid_amounts_are_rejected_deterministically(bad_amount):
    with pytest.raises(IngestionError, match="Invalid amount"):
        normalize_operation(_payment(amount=bad_amount))


def test_negative_payment_amount_is_rejected():
    with pytest.raises(IngestionError, match="non-negative"):
        normalize_operation(_payment(amount="-0.01"))


def test_path_payment_non_finite_amount_is_rejected():
    payload = _payment(
        type="path_payment_strict_send",
        source_amount="NaN",
        destination_amount="9.5",
        amount="9.5",
        source_asset_type="native",
        path=[],
    )

    with pytest.raises(IngestionError, match="Invalid amount"):
        normalize_path_payment_hops(payload)
