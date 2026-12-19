"""Tests for preserving source ledger and transaction identifiers (issue #1147)."""

import json

import pytest

from astroml.ingestion import normalizer
from astroml.ingestion.normalizer import (
    normalize_operation,
    normalize_path_payment_hops,
    restore_record,
    restore_transaction,
    snapshot_transaction,
)
from astroml.utils.exceptions import IngestionError

TOID = 53919019438081  # decodes to ledger 12554
LEDGER = 12554


def _payment(**overrides):
    payload = {
        "id": str(TOID),
        "type": "payment",
        "source_account": "G_SENDER",
        "to": "G_RECEIVER",
        "amount": "10.5",
        "asset_type": "native",
        "created_at": "2024-01-15T12:30:00Z",
        "transaction_hash": "AbCd" + "0" * 60,
    }
    payload.update(overrides)
    return payload


def test_operation_id_and_ledger_are_preserved_from_toid():
    tx = normalize_operation(_payment())

    assert tx.operation_id == TOID
    assert tx.ledger_sequence == LEDGER
    assert tx.hop_index == 0
    assert tx.transaction_hash == "AbCd" + "0" * 60


def test_explicit_source_ledger_is_preserved_even_without_operation_id():
    tx = normalize_operation(_payment(id=None, ledger=777))

    assert tx.ledger_sequence == 777
    assert tx.operation_id is None


def test_explicit_ledger_sequence_takes_precedence_over_toid_ledger():
    tx = normalize_operation(_payment(ledger_sequence=2000))

    assert tx.ledger_sequence == 2000
    assert tx.operation_id == TOID


def test_transaction_hash_case_and_value_are_preserved_verbatim():
    tx = normalize_operation(_payment(transaction_hash="DeadBeef" + "a" * 56))

    assert tx.transaction_hash == "DeadBeef" + "a" * 56


def test_snapshot_and_restore_preserve_identifiers_through_json():
    tx = normalize_operation(_payment())

    restored = restore_transaction(json.loads(json.dumps(snapshot_transaction(tx))))

    assert restored.ledger_sequence == tx.ledger_sequence
    assert restored.operation_id == tx.operation_id
    assert restored.hop_index == tx.hop_index
    assert restored.transaction_hash == tx.transaction_hash


def test_legacy_snapshot_without_identifiers_still_restores():
    snapshot = snapshot_transaction(normalize_operation(_payment()))
    for key in ("ledger_sequence", "operation_id", "hop_index"):
        del snapshot[key]

    restored = restore_transaction(snapshot)

    assert restored.ledger_sequence is None
    assert restored.operation_id is None
    assert restored.hop_index == 0


def test_cli_records_preserve_identifiers_and_restore(tmp_path, capsys):
    src = tmp_path / "ops.json"
    src.write_text(json.dumps([_payment()]))

    assert normalizer.main([str(src)]) == 0
    record = json.loads(capsys.readouterr().out.splitlines()[0])

    assert record["ledger_sequence"] == LEDGER
    assert record["operation_id"] == TOID
    assert record["hop_index"] == 0
    restored = restore_record(record)
    assert (restored.ledger_sequence, restored.operation_id, restored.hop_index) == (
        LEDGER,
        TOID,
        0,
    )


def test_path_payment_hops_preserve_operation_identifiers_and_real_hash():
    payload = _payment(
        type="path_payment_strict_send",
        source_amount="10.5",
        destination_amount="9.5",
        amount="9.5",
        source_asset_type="native",
        path=[{"asset_type": "native"}],
        transaction_hash="e" * 64,
    )

    hops = normalize_path_payment_hops(payload)

    assert len(hops) == 2
    for expected_index, hop in enumerate(hops):
        assert hop.ledger_sequence == LEDGER
        assert hop.operation_id == TOID
        assert hop.hop_index == expected_index
        assert hop.transaction_hash == "e" * 64


@pytest.mark.parametrize("bad_id", ["not-a-number", -1, True])
def test_invalid_operation_id_is_rejected_with_field_context(bad_id):
    with pytest.raises(IngestionError, match="operation id") as excinfo:
        normalize_operation(_payment(id=bad_id))

    assert excinfo.value.context["field"] == "operation id"


def test_invalid_explicit_ledger_is_rejected_with_field_context():
    with pytest.raises(IngestionError, match="ledger sequence") as excinfo:
        normalize_operation(_payment(ledger="abc"))

    assert excinfo.value.context["field"] == "ledger sequence"


def test_blank_transaction_hash_is_rejected():
    with pytest.raises(IngestionError, match="transaction_hash"):
        normalize_operation(_payment(transaction_hash="   "))


def test_restore_rejects_invalid_identifier_type():
    snapshot = snapshot_transaction(normalize_operation(_payment()))
    snapshot["operation_id"] = "not-an-int"

    with pytest.raises(ValueError, match="operation_id"):
        restore_transaction(snapshot)
