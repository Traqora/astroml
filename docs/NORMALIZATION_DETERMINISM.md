# Normalization determinism (v1)

`normalize_operation` and `normalize_path_payment_hops` are pure deterministic
functions of their input payload:

- The input dictionary is never mutated. Repeated calls with the same payload
  produce records with identical field values and identical
  `snapshot_transaction` output.
- Key order in the input dictionary does not affect output.
- Timestamps are normalized to UTC. Equivalent instants written as `Z`,
  `+00:00`, another offset such as `+02:00`, or without an offset (treated as
  UTC) all produce the same `timestamp` and the same ISO-8601 snapshot string
  (`...+00:00`).
- `snapshot_transaction` uses a fixed field order, and the normalizer CLI emits
  JSON with sorted keys, so identical input yields byte-for-byte identical CLI
  output.
- Path-payment hop sentinel accounts are derived only from the transaction hash
  and hop index, so hop normalization is deterministic as well.
- Non-finite (`NaN`, `inf`, `-inf`) and unparseable amounts are rejected with
  `IngestionError` instead of leaking non-JSON-safe numbers into normalized
  records.

The determinism contract is covered by `tests/test_normalizer_determinism.py`.
