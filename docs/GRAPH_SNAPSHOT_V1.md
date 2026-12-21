# Graph snapshot edges (v1)

`iter_db_snapshots` and `iter_db_snapshot_edges` read normalized payment rows
from `normalized_transactions` and expose each payment as an `Edge` with:

| Field | Contract |
| --- | --- |
| `src`, `dst` | Directed sender and receiver account identifiers. |
| `timestamp` | UTC epoch seconds derived from the normalized ledger timestamp. |
| `asset` | Canonical normalized asset identity, such as `XLM` or `USDC:G...`. |
| `amount` | The normalized transfer amount, when present. |

Naive database timestamps are interpreted as UTC, so snapshot results do not
depend on the host timezone. Rows without a receiver and self-payments are not
graph edges. Older edge inputs without an asset retain compatibility and use
`UNKNOWN`; a blank or non-string asset on a payment row is rejected instead of
being silently dropped.

Database-backed windows use the normalized transaction ordering
`(timestamp, ledger_sequence, operation_id, hop_index, id)`. In-memory window
sorting is deterministic by timestamp, endpoints, asset, and amount. All
builders use the same edge conversion, so streaming and materialized snapshots
preserve the same timestamp and asset values. This v1 graph contract does not
expand unsupported Stellar operations into payments; normalization boundaries
are listed in
[NORMALIZATION_SUPPORTED_OPERATIONS.md](NORMALIZATION_SUPPORTED_OPERATIONS.md).