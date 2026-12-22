"""Rejected-record measurement and reporting during normalization (#1153)."""

import logging

import pytest

from astroml.ingestion.normalizer import (
    NormalizationStats,
    normalize_batch,
    normalize_operation,
)

ISSUER = "G" + "D" * 55


def _op(**extra):
    return {
        "id": "123",
        "type": "payment",
        "source_account": "G_SENDER",
        "to": "G_RECEIVER",
        "amount": "10",
        "asset_type": "native",
        "created_at": "2024-01-15T12:30:00Z",
        "transaction_hash": "a_hash",
        **extra,
    }


def test_batch_counts_accepted_records_and_rejected_operations():
    operations = [
        _op(),
        _op(transaction_hash="b_hash"),
        _op(transaction_hash="c_hash", asset_type="credit_alphanum4", asset_code="bad code!", asset_issuer=ISSUER),
        _op(transaction_hash="d_hash", created_at="not-a-date"),
    ]

    records, stats = normalize_batch(operations)

    assert len(records) == 2
    assert stats.accepted_records == 2
    assert stats.rejected_operations == 2
    assert stats.rejected_by_reason == {"INGESTION_ERROR": 1, "created_at": 1}
    assert stats.to_dict() == {
        "accepted_records": 2,
        "rejected_operations": 2,
        "rejected_by_reason": {"INGESTION_ERROR": 1, "created_at": 1},
    }


def test_stats_accumulate_across_batches():
    shared = NormalizationStats()
    _, shared = normalize_batch([_op()], stats=shared)
    _, shared = normalize_batch([{**_op(), "created_at": "nope"}], stats=shared)

    assert shared.accepted_records == 1
    assert shared.rejected_operations == 1
    assert shared.rejected_by_reason == {"created_at": 1}


def test_merge_combines_independent_counters():
    first = NormalizationStats(accepted_records=2, rejected_operations=1, rejected_by_reason={"type": 1})
    second = NormalizationStats(accepted_records=3, rejected_operations=2, rejected_by_reason={"type": 1, "asset": 1})
    first.merge(second)
    assert first.to_dict() == {
        "accepted_records": 5,
        "rejected_operations": 3,
        "rejected_by_reason": {"asset": 1, "type": 2},
    }


def test_hop_expansion_counts_each_emitted_record():
    payload = {
        "id": "999",
        "type": "path_payment_strict_send",
        "source_account": "G_SENDER",
        "to": "G_RECEIVER",
        "source_amount": "50.0",
        "destination_amount": "48.5",
        "amount": "48.5",
        "asset_type": "credit_alphanum4",
        "asset_code": "USDC",
        "asset_issuer": ISSUER,
        "source_asset_type": "native",
        "path": [
            {"asset_type": "credit_alphanum4", "asset_code": "BTC", "asset_issuer": ISSUER}
        ],
        "created_at": "2024-01-15T13:00:00Z",
        "transaction_hash": "path_hash",
    }

    records, stats = normalize_batch([payload], expand_hops=True)

    assert len(records) == 2
    assert stats.accepted_records == 2
    assert stats.rejected_operations == 0


def test_on_error_callback_receives_payload_and_typed_error():
    seen = []
    normalize_batch(
        [{**_op(), "created_at": "nope"}],
        on_error=lambda operation, error: seen.append((operation["type"], error.context["field"])),
    )
    assert seen == [("payment", "created_at")]


def test_rejections_are_logged_by_default(caplog):
    with caplog.at_level(logging.WARNING):
        normalize_batch([{**_op(), "created_at": "nope"}])
    assert any("Rejected operation" in record.message for record in caplog.records)


def test_programming_errors_are_not_counted_as_rejections():
    with pytest.raises(TypeError):
        normalize_batch([None])
