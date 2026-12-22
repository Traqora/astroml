# V1 Operations

## Snapshot build reporting

Each successful database-backed `SnapshotWindow` exposes `build_duration_s`.
The snapshot logger emits structured fields `window_index`,
`duration_seconds`, `node_count`, and `edge_count`. These operational values
are intentionally not part of deterministic snapshot lineage. The graph CLI
also prints duration and graph size in its normal summary; `--memory-profile`
adds memory measurements. The synthetic CLI mode works without a database.

## Ingestion retry classification

`AstroMLError.retryable` controls retries for application-level ingestion
errors. `SourceUnavailableError` is retryable; `ParseError` and base
`IngestionError` are permanent by default. The enhanced Horizon stream raises
permanent errors without another request or backoff. Transport connection
errors and rate limits retain their dedicated bounded retry policies.

## File path preflight

The synthetic fraud injector validates its input, output, and optional summary
paths before loading or transforming transactions. The input must be a
readable regular file; destinations must not be directories, their nearest
existing parent must be writable, and all supplied paths must resolve to
different files. Missing output parent directories are created only after all
paths pass validation. Invalid paths fail before the source file is modified.

## Account feature schema and configured windows

The required v1 account feature table has exactly four columns:
`account_id` (non-null string), `feature_name` (non-null string),
`feature_value` (non-null float), and `timestamp` (non-null datetime). The
supported feature names are `transaction_frequency`,
`incoming_transaction_count`, and `outgoing_transaction_count`. Validate a table with
`validate_dataframe(df, "v1_account_feature")`.
V1 account-feature writes are exact: missing required columns, extra columns,
unsupported feature names, null feature values, and incompatible dtypes are
rejected before storage. Validation is enabled by default;
`validate_schema=False` is an explicit opt-out and is not recommended for v1
account batches.

`compute_transaction_frequency(df, window="7d", snapshot_time=...)` returns
that schema. `window` accepts duration strings (`"7d"`, `"24h"`, `"30m"`,
`"60s"`), a `pandas.Timedelta`, or a number of days. `window_days` is an alias
for a numeric window; `as_of` is an alias for `snapshot_time`. Supplying both
aliases for the same argument is an error.

The computation uses the inclusive interval
`[snapshot_time - window, snapshot_time]` and never reads transactions after
the snapshot time. `feature_value` is the number of transactions in that
interval divided by the window length in days. Rows are ordered by
`account_id`, making a fixed snapshot deterministic regardless of input order.
Accounts with no transaction in the window are omitted. An empty input with an
explicit `snapshot_time` returns an empty table with the four schema columns;
without a snapshot time it raises `ValueError`. Invalid windows, conflicting
aliases, and missing input columns also raise `ValueError`.

```python
import pandas as pd

from astroml.features import compute_transaction_frequency

df = pd.DataFrame(
    {
        "account_id": ["a1", "a1", "a2"],
        "timestamp": ["2024-01-01", "2024-01-05", "2024-01-09"],
    }
)
features = compute_transaction_frequency(df, "7d", snapshot_time="2024-01-08")
```

This path uses in-memory pandas data and does not require PostgreSQL, Redis,
or any other optional service.

`compute_incoming_outgoing_transaction_counts(df, window="7d",
snapshot_time=...)` accepts transaction columns `source_account`,
`destination_account`, and `timestamp`. It returns both directional counts
for every account involved in a transaction in the inclusive trailing window.
The counts are non-negative floats to match the v1 feature table schema;
accounts with no transactions in the window are omitted, while accounts with
transactions in only one direction receive zero for the other. Self-transfers
count once as incoming and once as outgoing. Results are ordered by account and
feature name, and transactions after `snapshot_time` are ignored. The same
window formats and `as_of`/`window_days` aliases as
`compute_transaction_frequency` are supported.
An empty input requires an explicit `snapshot_time` and returns an empty table
with the v1 columns.

```python
from astroml.features import compute_incoming_outgoing_transaction_counts

counts = compute_incoming_outgoing_transaction_counts(
    transactions,
    window="7d",
    snapshot_time="2024-01-08",
)
```

Like the frequency computation, this uses in-memory pandas data and requires no
database, Redis, or other optional service.
Stored v1 account features can be read for one account at an exact snapshot
timestamp:

```python
features = store.get_features_by_account_snapshot(
    "account_features",
    "GAAZI...",
    "2024-01-08",
)
```

The read requires the stored frame to have `account_id` and `timestamp`
columns. It filters both values before returning. An account or snapshot with
no stored match returns an empty DataFrame; an unregistered feature or missing
file returns `None`. Exact reads bypass the cache and do not fall back to
another snapshot.
## Asset diversity from normalized asset identifiers

`compute_asset_diversity_features(df, account_col="account_id", asset_col="asset", snapshot_time=...)`
groups a transaction table by account and emits two v1-schema feature rows
per account: `unique_asset_count` (the number of distinct normalized asset
identifiers the account interacted with) and `asset_entropy` (the Shannon
entropy, in bits, of the account's interaction distribution across those
assets). Asset identifiers are expected in the normalized form produced by
the ingestion normalizer, for example `"native"` or `"CODE:ISSUER"`.

An account that only ever interacted with one asset has `asset_entropy`
exactly `0.0`. `unique_asset_count` and `asset_entropy` are computed from the
same per-account asset interaction counts, so both rows for an account are
always produced together. An empty input returns an empty table with the
four schema columns. Missing required columns or null values in `account_col`
or `asset_col` raise `ValueError`. Unlike `compute_transaction_frequency`,
there is no trailing time window: diversity is computed over the full set of
rows passed in for each account, and `snapshot_time` only sets the timestamp
recorded on the output rows (defaulting to the current UTC time).

```python
import pandas as pd

from astroml.features import compute_asset_diversity_features

df = pd.DataFrame(
    {
        "account_id": ["a1", "a1", "a2"],
        "asset": ["native", "USDC:GISSUER", "native"],
    }
)
features = compute_asset_diversity_features(df, snapshot_time="2024-01-08")
```

This path also uses in-memory pandas data and does not require PostgreSQL,
Redis, or any other optional service.

### Accounts with no observed transactions

By default, an account with no rows in the input table is simply absent from
the output, the same convention `compute_transaction_frequency` uses for
accounts with no transactions in the configured window. Pass an explicit
`known_accounts` (any iterable of account identifiers) to make that behavior
explicit for a caller that needs a feature row for every account it tracks,
regardless of transaction history: accounts in `known_accounts` with no
matching rows in `df` are included with `unique_asset_count = 0.0` and
`asset_entropy = 0.0`, instead of being silently dropped. Accounts that do
appear in `df` are unaffected by `known_accounts` and keep their computed
values; listing them in `known_accounts` is a no-op. This also holds for a
completely empty `df`, as long as `known_accounts` is non-empty.

## Startup model loading

Set `MODEL_ARTIFACT_PATH` to a trusted local model artifact to load it once
during API lifespan startup. `MODEL_NAME` selects its in-process name and
defaults to `default`. Missing or unreadable artifacts fail startup before
the batch scheduler is started. The default loader deserializes trusted
Python pickle artifacts; provide a custom `ModelLoader(artifact_loader=...)`
for other formats or safer deserialization. Models remain cached by name and
resolved path for the process lifetime; requesting the same name from a
different path is an error.