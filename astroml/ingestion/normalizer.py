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
from collections.abc import Sequence
from datetime import datetime, timezone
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
def _normalize_timestamp(iso_string: str) -> datetime:
    """Parse a Horizon timestamp into a canonical UTC datetime.

    Equivalent instants expressed with different offsets (``Z``, ``+00:00``,
    ``+02:00``) or without an offset (treated as UTC) all normalize to the same
    value, so downstream snapshots and JSON records are identical for the same
    instant.
    """
    parsed = _parse_datetime(iso_string)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_amount(value: Any) -> float | None:
    """Parse an amount deterministically, rejecting non-finite values."""
    if value is None:
        return None
    try:
        amount = float(value)
    except (TypeError, ValueError) as exc:
        raise IngestionError(f"Invalid amount: {value!r}", amount=value) from exc
    if not math.isfinite(amount):
        raise IngestionError(f"Invalid amount: expected a finite number, got {value!r}")
    return amount
#: Fields every Horizon operation payload must carry before normalization.
#: Optional fields (``id``, destination, amount, asset metadata) are handled by
#: their extractors instead of being required here.
_REQUIRED_OPERATION_FIELDS: tuple[str, ...] = (
    "type",
    "source_account",
    "created_at",
    "transaction_hash",
)


def _require_operation_field(data: dict, field: str) -> Any:
    """Return ``field`` or raise a descriptive :class:`IngestionError`.

    Missing optional fields are handled by the individual extractors; this
    guard only covers fields the normalized record cannot be built without.
    """
    value = data.get(field)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise IngestionError(
            f"Operation is missing required field {field!r}",
            field=field,
            operation_type=data.get("type"),
        )
    return value


def _validated_operation_fields(data: dict) -> dict[str, Any]:
    """Validate and return the required operation fields exactly once."""
    return {field: _require_operation_field(data, field) for field in _REQUIRED_OPERATION_FIELDS}

def _parse_identifier_int(value: Any, field_name: str) -> int | None:
    """Parse an optional non-negative integer identifier preserve its value."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise IngestionError(
            f"Invalid {field_name}: expected a non-negative integer, got boolean",
            field=field_name,
            value=value,
        )
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise IngestionError(
            f"Invalid {field_name}: expected a non-negative integer, got {value!r}",
            field=field_name,
            value=value,
        ) from exc
    if parsed < 0:
        raise IngestionError(
            f"Invalid {field_name}: expected a non-negative integer, got {parsed}",
            field=field_name,
            value=value,
        )
    return parsed


def _extract_transaction_hash(data: dict) -> str:
    """Return the source transaction hash verbatim, rejecting empty values."""
    transaction_hash = data["transaction_hash"]
    if not isinstance(transaction_hash, str) or not transaction_hash.strip():
        raise IngestionError(
            f"Invalid transaction_hash: expected a non-empty string, got {transaction_hash!r}",
            transaction_hash=transaction_hash,
        )
    return transaction_hash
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

    Source identifiers are preserved when the payload supplies them:

    - ``operation_id`` comes from Horizon's ``id`` field.
    - ``ledger_sequence`` prefers an explicit ``ledger_sequence`` field, then an
      explicit ``ledger`` field. If neither is supplied, it is recovered from
      Horizon's toid operation id (``ledger << 32 | ...``).

    Payloads with no operation id still keep an explicit ledger; payloads with
    neither yield ``(None, None)``: the row is then written without a natural
    key instead of being keyed on a guess, which keeps the ingest path working
    for synthetic or partial input.
    """
    operation_id = _parse_identifier_int(data.get("id"), "operation id")

    explicit_ledger = data.get("ledger_sequence")
    if explicit_ledger is None:
        explicit_ledger = data.get("ledger")
    ledger_sequence = _parse_identifier_int(explicit_ledger, "ledger sequence")

    if ledger_sequence is None and operation_id is not None:
        ledger_sequence = ledger_sequence_from_operation_id(operation_id)
    return (ledger_sequence, operation_id)


def normalize_operation(data: dict) -> NormalizedTransaction:
    """Transform raw horizon operation data into a NormalizedTransaction.

    For path payments use :func:`normalize_path_payment_hops` instead to
    get one record per hop.

    Raises:
        IngestionError: when a required operation field (type,
            source_account, created_at, transaction_hash) is missing or blank.
            Optional fields (operation id, destination, amount, asset) are
            normalized explicitly to ``None``/``"UNKNOWN"`` instead.
    """
    fields = _validated_operation_fields(data)
    op_type = fields["type"]
    sender = fields["source_account"]
    receiver = _extract_destination(data, op_type)

    amount = _parse_amount(_extract_amount(data))

    normalized_asset = extract_asset_string(data)

    timestamp = _normalize_timestamp(data["created_at"])
    timestamp = _parse_datetime(fields["created_at"])
    transaction_hash = fields["transaction_hash"]
    timestamp = _parse_datetime(data["created_at"])
    transaction_hash = _extract_transaction_hash(data)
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

    Raises:
        IngestionError: when a required operation field is missing or blank.
            Validation happens before hop extraction so malformed payloads
            never surface as raw ``KeyError``.
    """
    fields = _validated_operation_fields(data)
    if fields["type"] not in _PATH_PAYMENT_TYPES:
        return [normalize_operation(data)]

    hops = extract_path_payment_hops(data)
    if not hops:
        return [normalize_operation(data)]

    timestamp = _normalize_timestamp(data["created_at"])
    timestamp = _parse_datetime(fields["created_at"])
    transaction_hash = fields["transaction_hash"]
    timestamp = _parse_datetime(data["created_at"])
    transaction_hash = _extract_transaction_hash(data)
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
            amount=_parse_amount(hop["amount"]),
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
        "ledger_sequence": tx.ledger_sequence,
        "operation_id": tx.operation_id,
        "hop_index": tx.hop_index,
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
        "ledger_sequence": tx.ledger_sequence,
        "operation_id": tx.operation_id,
        "hop_index": tx.hop_index,
        "sender": tx.sender,
        "receiver": tx.receiver,
        "asset": tx.asset,
        "amount": float(tx.amount) if tx.amount is not None else None,
        "timestamp": tx.timestamp.isoformat(),
    }


def _restore_optional_identifier(
    data: dict[str, Any],
    field_name: str,
    *,
    default: int | None = None,
) -> int | None:
    """Read an optional identifier from a snapshot/record, validating its type."""
    value = data.get(field_name, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"invalid {field_name}: expected a non-negative integer or null, got {value!r}"
        )
    return value


def restore_transaction(snapshot: dict[str, Any]) -> NormalizedTransaction:
    """Rebuild a NormalizedTransaction from :func:`snapshot_transaction` output (issue #978).

    Source identifiers (``ledger_sequence``, ``operation_id``, ``hop_index``)
    are restored when present. Snapshots written before those fields existed
    still restore, with the identifiers set to ``None`` (and ``hop_index`` 0).

    Args:
        snapshot: Snapshot dict containing every normalized field.

    Returns:
        A new, unpersisted NormalizedTransaction.

    Raises:
        ValueError: if a required field is missing, the timestamp or an
            identifier is invalid.
    """
    missing = [f for f in _SNAPSHOT_FIELDS if f not in snapshot]
    if missing:
        raise ValueError(f"snapshot missing fields: {missing}")
    amount = snapshot["amount"]
    return NormalizedTransaction(
        transaction_hash=snapshot["transaction_hash"],
        ledger_sequence=_restore_optional_identifier(snapshot, "ledger_sequence"),
        operation_id=_restore_optional_identifier(snapshot, "operation_id"),
        hop_index=_restore_optional_identifier(snapshot, "hop_index", default=0) or 0,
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
        ValueError: if a field is missing, an identifier is invalid, or the
            timestamp is not ISO-8601.
    """
    missing = [f for f in _RECORD_FIELDS if f not in record]
    if missing:
        raise ValueError(f"record missing fields: {missing}")
    amount = record["amount"]
    return NormalizedTransaction(
        transaction_hash=record["transaction_hash"],
        ledger_sequence=_restore_optional_identifier(record, "ledger_sequence"),
        operation_id=_restore_optional_identifier(record, "operation_id"),
        hop_index=_restore_optional_identifier(record, "hop_index", default=0) or 0,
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
            print(json.dumps(_to_record(tx), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
