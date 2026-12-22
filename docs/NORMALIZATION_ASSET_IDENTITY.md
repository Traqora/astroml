# Normalization: asset identity (v1)

`astroml.ingestion.parsers.extract_asset_string` and
`astroml.ingestion.parsers.normalize_asset_identity` produce one canonical
`asset` string for every normalized record, including each path-payment hop.

## Canonical identities

| Descriptor | Normalized identity |
| --- | --- |
| `asset_type: "native"` | `XLM` |
| `asset_code: "USDC"`, `asset_issuer: "G..."` | `USDC:G...` |
| `asset_type: "credit_alphanum4"` with code but no issuer | rejected (`IngestionError`) |
| issuer present without a code | rejected (`IngestionError`) |
| no asset fields at all | `UNKNOWN` |

Rules:

- Two assets with the same code but different issuers are always distinct
  (`USDC:GAAA...` vs `USDC:GBBB...`); the issuer is mandatory for assets whose
  `asset_type` is `credit_alphanum4` or `credit_alphanum12`.
- Issuers are canonicalized to upper case because Stellar StrKey public keys
  are upper-case base32. Asset codes are kept verbatim because Stellar asset
  codes are case-sensitive.
- For path payments, prefixed descriptors (`source_asset_type`,
  `source_asset_code`, `source_asset_issuer`) are read only from their prefixed
  keys; a missing source descriptor becomes `UNKNOWN` rather than inheriting
  the destination asset's identity.
- Asset codes must be 1-12 alphanumeric characters and issuers must be a `G`
  followed by 55 alphanumeric characters. Malformed values raise
  `IngestionError` at the normalization boundary.

`normalize_operation` returns the canonical identity in `NormalizedTransaction.asset`;
`normalize_path_payment_hops` applies the same rules to every hop (source,
intermediate path assets, and destination).
