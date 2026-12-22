# Normalization fixture coverage (v1)

Supported operation types have JSON fixture coverage under
`tests/fixtures/normalization/`:

- `supported/payment.json`
- `supported/create_account.json`
- `supported/account_merge.json`
- `supported/path_payment_strict_send.json`
- `supported/path_payment_strict_receive.json`
- `invalid/malformed_asset_payment.json` (expects `IngestionError`)
- `invalid/missing_transaction_hash.json` (expects `KeyError`)

Each supported fixture contains:

| Key | Meaning |
| --- | --- |
| `operation_type` | Horizon operation type being covered. |
| `expand_hops` | `true` to run `normalize_path_payment_hops`; `false` for `normalize_operation`. |
| `operation` | Raw Horizon-style operation payload. |
| `expected` | Exact list of normalized records (including `ledger_sequence`, `operation_id`, `hop_index`, account fields, asset, amount and UTC timestamp). |

Invalid fixtures contain `operation`, `expect_error_type` and
`expect_error_match`; the test asserts the normalizer fails with that error
instead of silently producing a record.

Run the fixture suite with:

```bash
pytest -q tests/test_normalizer_fixtures.py
```

To add coverage for another supported operation type, add a JSON file to
`supported/` using the schema above. The test also asserts that every type in
`EXPECTED_SUPPORTED_TYPES` has at least one fixture.
