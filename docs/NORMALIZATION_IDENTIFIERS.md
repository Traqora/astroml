# Normalization: source ledger and transaction identifiers (v1)

Normalized records preserve the identifiers supplied by the source payload so
an activity row can always be traced back to its ledger and transaction.

## Identifier fields

| Field | Source | Behaviour |
| --- | --- | --- |
| `transaction_hash` | payload `transaction_hash` | Preserved verbatim (case and value unchanged); missing raises `KeyError`, blank/non-string raises `IngestionError`. |
| `operation_id` | payload `id` | Parsed as a non-negative integer and preserved; missing/`null` yields `None`. |
| `ledger_sequence` | `ledger_sequence`, else `ledger`, else decoded from the Horizon toid operation id | Explicit source ledger takes precedence over the ledger decoded from `id`; missing all three yields `None`. |
| `hop_index` | normalizer | `0` for normal operations; zero-based hop index for `normalize_path_payment_hops`. All hops of one path payment share `ledger_sequence`, `operation_id` and the real `transaction_hash`. |

Malformed identifiers (`id`, `ledger`, or `ledger_sequence` that are not
non-negative integers, including booleans) raise `IngestionError` with the
offending field named in the message and the exception context.

## Snapshots and CLI records

`snapshot_transaction` and the normalizer CLI records include
`ledger_sequence`, `operation_id` and `hop_index` alongside the transfer
fields. `restore_transaction` and `restore_record` restore those identifiers
when present and still accept legacy snapshots that predate them (restoring
with `ledger_sequence=None`, `operation_id=None`, `hop_index=0`). Invalid
identifier types in a snapshot/record raise `ValueError`.
