# Normalized record fields (v1)

Every record emitted by `astroml.ingestion.normalizer` is a
`NormalizedTransaction` with the fields below. The contract is declared in
`astroml.ingestion.normalizer.NORMALIZED_FIELDS` and enforced by
`validate_normalized_record`, which runs on every record returned by
`normalize_operation` and `normalize_path_payment_hops`.

## Account fields

| Field | Type | Nullable | Meaning |
| --- | --- | --- | --- |
| `sender` | string | no | Source account for the operation; must be a non-empty string. |
| `receiver` | string | yes | Destination account, or `None` when the operation has no destination (for example `change_trust` or `set_options`). |

Account values are preserved verbatim (no case changes) because v1 treats
account identifiers as opaque source strings; checksum validation belongs to
the upstream ingestion boundary.

## Transaction fields

| Field | Type | Nullable | Meaning |
| --- | --- | --- | --- |
| `transaction_hash` | string | no | Source transaction hash, preserved verbatim. |
| `ledger_sequence` | integer | yes | Ledger sequence recovered from the Horizon operation id, or from an explicit `ledger` / `ledger_sequence` payload field. `None` only for payloads with neither. |
| `operation_id` | integer | yes | Horizon operation id. `None` only for payloads without an `id`. |
| `hop_index` | integer | no | Zero-based position of this record within the operation. Always `0` except for expanded path-payment hops. |
| `asset` | string | no | Canonical asset identity (`XLM`, `code:issuer`, or `UNKNOWN`). |
| `amount` | number | yes | Non-negative, finite transfer amount, or `None` when the operation has no amount. |
| `timestamp` | datetime | no | Timezone-aware operation timestamp. |

## Validation and failure behaviour

`validate_normalized_record(record)` accepts either a `NormalizedTransaction`
or a mapping with the same keys. It returns the validated values or raises
`IngestionError` listing every invalid or missing field in the message and in
the exception's `errors` context entry. Examples of rejected records include an
empty `sender`, a missing `transaction_hash`, a negative or non-finite
`amount`, or a naive `timestamp`.

The ORM table `normalized_transactions` stores the same fields plus a
surrogate `id` primary key; the v1 record contract intentionally excludes the
database-generated `id`.
