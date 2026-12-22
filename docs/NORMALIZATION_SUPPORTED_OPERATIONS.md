# Normalization: supported and unsupported operation types (v1)

`astroml.ingestion.normalizer.normalize_operation` turns one Horizon operation into one
`NormalizedTransaction` row. It does **not** reject operation types it does not understand;
it extracts the fields it knows and leaves the rest empty.

See [NORMALIZATION_V1_FIELDS.md](NORMALIZATION_V1_FIELDS.md) for the field-level
contract on normalized account and transaction fields.

## Supported (fully mapped)

| Operation type | Receiver | Amount | Asset |
| --- | --- | --- | --- |
| `payment` | `to` | `amount` | payment asset |
| `create_account` | `account` | `starting_balance` | `UNKNOWN` (no asset fields in the payload) |
| `account_merge` | `into` | none (not in the operation payload) | `UNKNOWN` |
| `path_payment_strict_send` / `path_payment_strict_receive` | `to` | `destination_amount`, else `source_amount` | via `normalize_path_payment_hops` (one record per hop) |

## Unsupported (v1)

Every other operation type, including `manage_data`, `bump_sequence`, `set_options`,
`change_trust`, `manage_sell_offer`, `manage_buy_offer`, `create_passive_sell_offer`,
`allow_trust`, `inflation`, `begin_sponsoring_future_reserves`, `end_sponsoring_future_reserves`,
`revoke_sponsorship`, `clawback`, `set_trust_line_flags`, liquidity pool operations,
claimable balance operations and `invoke_host_function`.

Behaviour for these, which is pinned by `tests/test_normalizer_unsupported_ops.py`:

- No exception is raised and one record is still produced, so the operation keeps its
  natural key (`ledger_sequence`, `operation_id`).
- `receiver` is `None` unless the payload happens to contain `to` or `destination_account`.
- `amount` is `None` unless the payload happens to contain `amount`, `starting_balance`,
  `destination_amount` or `source_amount`.
- `asset` is `UNKNOWN` when the payload carries no asset fields.
- Unsupported operations carry no transfer semantics, so downstream graph building should
  filter out rows with a null `receiver` or `amount`.
- A malformed asset code or issuer still raises `IngestionError`, supported type or not.

Full support for any of these types is out of scope for v1.
