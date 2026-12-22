"""Fixture coverage for supported v1 operation types (issue #1151).

Fixtures live in ``tests/fixtures/normalization``:

- ``supported/*.json`` each describe one supported operation and the exact
  normalized record(s) expected from it.
- ``invalid/*.json`` each describe a malformed operation and the error it must
  raise.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from astroml.ingestion.normalizer import (
    normalize_operation,
    normalize_path_payment_hops,
)
from astroml.utils.exceptions import IngestionError

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "normalization"
SUPPORTED_FIXTURES = sorted((FIXTURE_ROOT / "supported").glob("*.json"))
INVALID_FIXTURES = sorted((FIXTURE_ROOT / "invalid").glob("*.json"))

EXPECTED_SUPPORTED_TYPES = {
    "payment",
    "create_account",
    "account_merge",
    "path_payment_strict_send",
    "path_payment_strict_receive",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _normalized_dict(record) -> dict:
    return {
        "transaction_hash": record.transaction_hash,
        "ledger_sequence": record.ledger_sequence,
        "operation_id": record.operation_id,
        "hop_index": record.hop_index,
        "sender": record.sender,
        "receiver": record.receiver,
        "asset": record.asset,
        "amount": float(record.amount) if record.amount is not None else None,
        "timestamp": record.timestamp.isoformat(),
    }


def _normalize(fixture: dict) -> list[dict]:
    operation = fixture["operation"]
    if fixture["expand_hops"]:
        records = normalize_path_payment_hops(operation)
    else:
        records = [normalize_operation(operation)]
    return [_normalized_dict(record) for record in records]


def test_every_supported_operation_type_has_a_fixture():
    covered = {_load(path)["operation_type"] for path in SUPPORTED_FIXTURES}
    assert covered == EXPECTED_SUPPORTED_TYPES


@pytest.mark.parametrize(
    "fixture_path",
    SUPPORTED_FIXTURES,
    ids=[path.stem for path in SUPPORTED_FIXTURES],
)
def test_supported_operation_fixture_matches_expected_records(fixture_path):
    fixture = _load(fixture_path)

    assert _normalize(fixture) == fixture["expected"]


@pytest.mark.parametrize(
    "fixture_path",
    INVALID_FIXTURES,
    ids=[path.stem for path in INVALID_FIXTURES],
)
def test_invalid_operation_fixture_fails_with_expected_error(fixture_path):
    fixture = _load(fixture_path)
    error_types = {"IngestionError": IngestionError, "KeyError": KeyError}
    expected_type = error_types[fixture["expect_error_type"]]

    with pytest.raises(expected_type, match=fixture["expect_error_match"]):
        normalize_operation(fixture["operation"])
