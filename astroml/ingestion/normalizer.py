"""Transaction normalizer for extracting structured data from Horizon operations.

Two entry points cover the full operation surface:

- :func:`normalize_operation` — the general-purpose path. Use this for every
  operation type *except* path payments (``path_payment_strict_send`` /
  ``path_payment_strict_receive``). It always returns exactly one
  :class:`~astroml.db.schema.NormalizedTransaction`.
- :func:`normalize_path_payment_hops` — the path-payment-aware path. Path
  payments route funds through one or more intermediate assets, so a single
  Horizon operation can represent several distinct graph edges (one per hop).
  This function decomposes the operation into one
  :class:`~astroml.db.schema.NormalizedTransaction` per hop via
  :func:`astroml.ingestion.parsers.extract_path_payment_hops`, and
  transparently falls back to :func:`normalize_operation` for non-path-payment
  types (or if hop extraction finds nothing to expand), so callers that don't
  know the operation type ahead of time can call it uniformly instead of
  branching on ``data["type"]`` themselves.

Also usable as a CLI: ``python -m astroml.ingestion.normalizer --help``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from astroml.db.schema import NormalizedTransaction
from astroml.ingestion.parsers import (
    _PATH_PAYMENT_TYPES,
    _extract_amount,
    _extract_destination,
    _parse_datetime,
    extract_asset_string,
    extract_path_payment_hops,
    ledger_sequence_from_operation_id,
)
from astroml.utils.exceptions import IngestionError


@dataclass(frozen=True)
class NormalizedFieldSpec:
    """Declarative contract for one field of a normalized transaction record.

    The v1 normalizer emits :class:`~astroml.db.schema.NormalizedTransaction`
    rows whose shape is fixed by this contract.  Keeping the definition next
    to the normalizer (rather than only in the ORM model) makes the boundary
    explicit for callers that consume normalized records as well as for the
    normalizer itself.
    """

    name: str
    kind: str
    nullable: bool = False


#: Account fields identify the two endpoints of the normalized transfer.
#: ``sender`` is always present and non-empty; ``receiver`` is ``None`` when an
#: operation has no destination (for example ``change_trust`` or ``set_options``).
ACCOUNT_FIELDS: tuple[NormalizedFieldSpec, ...] = (
    NormalizedFieldSpec("sender", "str"),
    NormalizedFieldSpec("receiver", "str", nullable=True),
)

#: Transaction fields describe the on-chain operation that produced the
#: normalized transfer.  ``ledger_sequence`` and ``operation_id`` are nullable
#: only so synthetic/partial payloads without a Horizon operation id can still
#: be normalized; every Horizon payload yields both.
TRANSACTION_FIELDS: tuple[NormalizedFieldSpec, ...] = (
    NormalizedFieldSpec("transaction_hash", "str"),
    NormalizedFieldSpec("ledger_sequence", "int", nullable=True),
    NormalizedFieldSpec("operation_id", "int", nullable=True),
    NormalizedFieldSpec("hop_index", "int"),
    NormalizedFieldSpec("asset", "str"),
    NormalizedFieldSpec("amount", "float", nullable=True),
    NormalizedFieldSpec("timestamp", "datetime"),
)

NORMALIZED_FIELDS: tuple[NormalizedFieldSpec, ...] = ACCOUNT_FIELDS + TRANSACTION_FIELDS
NORMALIZED_FIELD_NAMES: tuple[str, ...] = tuple(spec.name for spec in NORMALIZED_FIELDS)


def _field_failure(spec: NormalizedFieldSpec, value: Any) -> str | None:
    """Return why ``value`` violates ``spec``, or ``None`` when it is valid."""
    if value is None:
        return None if spec.nullable else "must not be null"

    if spec.kind == "str":
        if not isinstance(value, str):
            return f"expected a string, got {type(value).__name__}"
        if not value.strip():
            return "expected a non-empty string"
        return None

    if spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"expected an integer, got {type(value).__name__}"
        if value < 0:
            return f"expected a non-negative integer, got {value}"
        return None

    if spec.kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            return f"expected a number, got {type(value).__name__}"
        if not math.isfinite(float(value)):
            return f"expected a finite number, got {value!r}"
        return None

    if spec.kind == "datetime":
        if not isinstance(value, datetime):
            return f"expected a datetime, got {type(value).__name__}"
        if value.tzinfo is None or value.utcoffset() is None:
            return "expected a timezone-aware datetime"
        return None

    raise ValueError(f"unknown field kind {spec.kind!r}")  # pragma: no cover - internal guard


def _read_field(record: Any, name: str) -> tuple[bool, Any]:
    """Read ``name`` from a mapping or object, reporting whether it exists."""
    if isinstance(record, Mapping):
        if name not in record:
            return False, None
        return True, record[name]
    if not hasattr(record, name):
        return False, None
    return True, getattr(record, name)


def validate_normalized_record(record: Any) -> dict[str, Any]:
    """Validate a normalized record against the v1 field contract.

    Args:
        record: A :class:`NormalizedTransaction` or a mapping with the same
            fields.

    Returns:
        The validated field values keyed by field name.

    Raises:
        IngestionError: if a required field is missing, a value has the wrong
            type, or a non-nullable field is null.  The error message names
            every offending field so callers can act on it without inspecting
            the record again.
    """
    failures: dict[str, str] = {}
    values: dict[str, Any] = {}

    for spec in NORMALIZED_FIELDS:
        present, value = _read_field(record, spec.name)
        if not present:
            failures[spec.name] = "missing required field"
            continue
        reason = _field_failure(spec, value)
        if reason is not None:
            failures[spec.name] = reason
        else:
            values[spec.name] = value

    if failures:
        detail = "; ".join(f"{name}: {reason}" for name, reason in failures.items())
        raise IngestionError(
            f"Invalid normalized transaction record ({detail})",
            errors=failures,
        )

    return values
logger = logging.getLogger(__name__)


@dataclass
class NormalizationStats:
    """Counters describing the outcome of one or more normalization batches.

    Records are counted per emitted ``NormalizedTransaction`` (a path payment
    can yield several), while rejections are counted per input operation, so
    ``accepted_records + rejected_operations`` is not a meaningful sum. Each
    rejection is attributed to the failing field when known, otherwise to the
    error code.
    """

    accepted_records: int = 0
    rejected_operations: int = 0
    rejected_by_reason: dict[str, int] = field(default_factory=dict)

    def record_accepted(self, count: int = 1) -> None:
        """Account for ``count`` successfully normalized records."""
        self.accepted_records += count

    def record_rejected(self, error: IngestionError) -> None:
        """Account for one rejected operation and the reason it failed."""
        self.rejected_operations += 1
        reason = str(error.context.get("field") or error.code)
        self.rejected_by_reason[reason] = (
            self.rejected_by_reason.get(reason, 0) + 1
        )

    def merge(self, other: "NormalizationStats") -> None:
        """Fold another stats object into this one."""
        self.accepted_records += other.accepted_records
        self.rejected_operations += other.rejected_operations
        for reason, count in other.rejected_by_reason.items():
            self.rejected_by_reason[reason] = (
                self.rejected_by_reason.get(reason, 0) + count
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe report of the counters."""
        return {
            "accepted_records": self.accepted_records,
            "rejected_operations": self.rejected_operations,
            "rejected_by_reason": dict(sorted(self.rejected_by_reason.items())),
        }


def normalize_batch(
    operations: Iterable[dict],
    *,
    stats: NormalizationStats | None = None,
    expand_hops: bool = False,
    on_error: Callable[[dict, IngestionError], None] | None = None,
) -> tuple[list[NormalizedTransaction], NormalizationStats]:
    """Normalize operations, counting rejected records instead of aborting.

    Args:
        operations: Raw Horizon operation payloads.
        stats: Optional counters to accumulate into (useful across batches).
        expand_hops: Use :func:`normalize_path_payment_hops` so path payments
            produce one record per hop.
        on_error: Optional callback invoked with the payload and the typed
            error for every rejected operation (for example, to log it).

    Returns:
        The accepted records and the updated counters. Only
        :class:`IngestionError` is treated as a rejection; programming errors
        propagate so they are never silently counted as bad input.
    """
    counters = stats if stats is not None else NormalizationStats()
    accepted: list[NormalizedTransaction] = []

    for operation in operations:
        try:
            records = (
                normalize_path_payment_hops(operation)
                if expand_hops
                else [normalize_operation(operation)]
            )
        except IngestionError as exc:
            counters.record_rejected(exc)
            if on_error is not None:
                on_error(operation, exc)
            else:
                logger.warning(
                    "Rejected operation during normalization: %s", exc.message,
                    extra={"context": exc.context},
                )
            continue
        accepted.extend(records)
        counters.record_accepted(len(records))

    return accepted, counters


def _parse_created_at(value: str) -> datetime:
    """Parse ``created_at`` and surface malformed values as an IngestionError."""
    try:
        return _parse_datetime(value)
    except ValueError as exc:
        raise IngestionError(
            f"Invalid created_at timestamp: {value!r}",
            field="created_at",
            value=value,
        ) from exc


def _natural_key(data: dict) -> tuple[int | None, int | None]:
    """Return ``(ledger_sequence, operation_id)`` for a raw operation payload.

    Horizon's operation id is a toid, so the ledger is recovered from it rather
    than read from a separate field.  Payloads with no id yield ``(None, None)``:
    the row is then written without a natural key instead of being keyed on a
    guess, which keeps the ingest path working for synthetic or partial input.
    """
    raw_id = data.get("id")
    if raw_id is None:
        return (None, None)
    operation_id = int(raw_id)
    return (ledger_sequence_from_operation_id(operation_id), operation_id)


def normalize_operation(data: dict) -> NormalizedTransaction:
    """Transform raw horizon operation data into a NormalizedTransaction.

    For path payments use :func:`normalize_path_payment_hops` instead to
    get one record per hop.
    """
    op_type = data["type"]
    sender = data["source_account"]
    receiver = _extract_destination(data, op_type)

    amount_str = _extract_amount(data)
    amount = float(amount_str) if amount_str is not None else None

    normalized_asset = extract_asset_string(data)

    timestamp = _parse_created_at(data["created_at"])
    transaction_hash = data["transaction_hash"]
    ledger_sequence, operation_id = _natural_key(data)

    record = NormalizedTransaction(
        transaction_hash=transaction_hash,
        ledger_sequence=ledger_sequence,
        operation_id=operation_id,
        hop_index=0,
        sender=sender,
        receiver=receiver,
        asset=normalized_asset,
        amount=amount,
        timestamp=timestamp,
    )
    validate_normalized_record(record)
    return record


def normalize_path_payment_hops(data: dict) -> list[NormalizedTransaction]:
    """Return one NormalizedTransaction per hop for a path payment operation.

    Every hop keeps the operation's real ``transaction_hash`` and the hop's
    position in ``hop_index``, which together with the operation id makes each
    hop a separate row that is still idempotent on retry.

    Falls back to a single record (via :func:`normalize_operation`) for
    non-path-payment types so callers can use this function uniformly.
    """
    if data.get("type") not in _PATH_PAYMENT_TYPES:
        return [normalize_operation(data)]

    hops = extract_path_payment_hops(data)
    if not hops:
        return [normalize_operation(data)]

    timestamp = _parse_created_at(data["created_at"])
    transaction_hash = data["transaction_hash"]
    ledger_sequence, operation_id = _natural_key(data)

    records = [
        NormalizedTransaction(
            transaction_hash=transaction_hash,
            ledger_sequence=ledger_sequence,
            operation_id=operation_id,
            hop_index=hop["hop_index"],
            sender=hop["from_account"],
            receiver=hop["to_account"],
            asset=hop["asset"],
            amount=hop["amount"],
            timestamp=timestamp,
        )
        for hop in hops
    ]
    for record in records:
        validate_normalized_record(record)
    return records


_SNAPSHOT_FIELDS = ("transaction_hash", "sender", "receiver", "asset", "amount", "timestamp")


def snapshot_transaction(tx: NormalizedTransaction) -> dict[str, Any]:
    """Serialise a NormalizedTransaction into a JSON-safe snapshot dict (issue #978).

    Args:
        tx: The normalized transaction to snapshot.

    Returns:
        Dict with the normalized fields; ``timestamp`` is ISO-8601 and
        ``amount`` is a float (or None).
    """
    return {
        "transaction_hash": tx.transaction_hash,
        "sender": tx.sender,
        "receiver": tx.receiver,
        "asset": tx.asset,
        "amount": float(tx.amount) if tx.amount is not None else None,
        "timestamp": tx.timestamp.isoformat(),
    }


# ---------------------------------------------------------------------------
# CLI — issue #990
# ---------------------------------------------------------------------------

_CLI_DESCRIPTION = (
    "Normalize raw Horizon operation JSON into NormalizedTransaction records. "
    "Input is a JSON object or array of operations; output is one JSON record per line."
)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``python -m astroml.ingestion.normalizer`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m astroml.ingestion.normalizer",
        description=_CLI_DESCRIPTION,
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="-",
        help="path to a JSON file of operations, or '-' for stdin (default: -)",
    )
    parser.add_argument(
        "--hops",
        action="store_true",
        help="expand path payments into one record per hop",
    )
    return parser


def _to_record(tx: NormalizedTransaction) -> dict[str, Any]:
    return {
        "transaction_hash": tx.transaction_hash,
        "sender": tx.sender,
        "receiver": tx.receiver,
        "asset": tx.asset,
        "amount": float(tx.amount) if tx.amount is not None else None,
        "timestamp": tx.timestamp.isoformat(),
    }


def restore_transaction(snapshot: dict[str, Any]) -> NormalizedTransaction:
    """Rebuild a NormalizedTransaction from :func:`snapshot_transaction` output (issue #978).

    Args:
        snapshot: Snapshot dict containing every normalized field.

    Returns:
        A new, unpersisted NormalizedTransaction.

    Raises:
        ValueError: if a required field is missing or the timestamp is invalid.
    """
    missing = [f for f in _SNAPSHOT_FIELDS if f not in snapshot]
    if missing:
        raise ValueError(f"snapshot missing fields: {missing}")
    amount = snapshot["amount"]
    return NormalizedTransaction(
        transaction_hash=snapshot["transaction_hash"],
        sender=snapshot["sender"],
        receiver=snapshot["receiver"],
        asset=snapshot["asset"],
        amount=float(amount) if amount is not None else None,
        timestamp=datetime.fromisoformat(snapshot["timestamp"]),
    )


_RECORD_FIELDS = ("transaction_hash", "sender", "receiver", "asset", "amount", "timestamp")


def restore_record(record: dict[str, Any]) -> NormalizedTransaction:
    """Restore a NormalizedTransaction from a CLI output record (issue #985).

    Inverse of the JSON records printed by :func:`main`, so a normalized
    snapshot written to disk can be reloaded without re-fetching Horizon.

    Args:
        record: One decoded JSON record as emitted by the CLI.

    Returns:
        A new, unpersisted NormalizedTransaction.

    Raises:
        ValueError: if a field is missing or the timestamp is not ISO-8601.
    """
    missing = [f for f in _RECORD_FIELDS if f not in record]
    if missing:
        raise ValueError(f"record missing fields: {missing}")
    amount = record["amount"]
    return NormalizedTransaction(
        transaction_hash=record["transaction_hash"],
        sender=record["sender"],
        receiver=record["receiver"],
        asset=record["asset"],
        amount=float(amount) if amount is not None else None,
        timestamp=datetime.fromisoformat(record["timestamp"]),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    args = build_parser().parse_args(argv)
    if args.input == "-":
        raw = sys.stdin.read()
    else:
        with open(args.input) as fh:
            raw = fh.read()
    data = json.loads(raw)
    ops = data if isinstance(data, list) else [data]
    normalize = normalize_path_payment_hops if args.hops else (lambda op: [normalize_operation(op)])
    for op in ops:
        for tx in normalize(op):
            print(json.dumps(_to_record(tx)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
