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
supported feature name is `transaction_frequency`. Validate a table with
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

## Startup model loading

Set `MODEL_ARTIFACT_PATH` to a trusted local model artifact to load it once
during API lifespan startup. `MODEL_NAME` selects its in-process name and
defaults to `default`. Missing or unreadable artifacts fail startup before
the batch scheduler is started. The default loader deserializes trusted
Python pickle artifacts; provide a custom `ModelLoader(artifact_loader=...)`
for other formats or safer deserialization. Models remain cached by name and
resolved path for the process lifetime; requesting the same name from a
different path is an error.