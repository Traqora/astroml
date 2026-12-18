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

## Startup model loading

Set `MODEL_ARTIFACT_PATH` to a trusted local model artifact to load it once
during API lifespan startup. `MODEL_NAME` selects its in-process name and
defaults to `default`. Missing or unreadable artifacts fail startup before
the batch scheduler is started. The default loader deserializes trusted
Python pickle artifacts; provide a custom `ModelLoader(artifact_loader=...)`
for other formats or safer deserialization. Models remain cached by name and
resolved path for the process lifetime; requesting the same name from a
different path is an error.