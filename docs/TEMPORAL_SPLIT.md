# Temporal train/test splits

`astroml.training.temporal_split` and `astroml.validation.leakage` split data so that
training never sees data from after the test period. This page states the boundary rules, so
callers know which timestamps land where and when an overlap is an error.

## Entry points

| Function | Input | Module |
|---|---|---|
| `temporal_train_test_split(df, time_col, *, cutoff=None, train_ratio=0.8)` | pandas DataFrame | `astroml.validation.leakage` |
| `temporal_graph_split(edges, *, cutoff=None, train_ratio=0.8, time_attr="timestamp")` | sequence of edges | `astroml.training.temporal_split` |
| `validate_temporal_split(train_df, test_df, time_col)` | two DataFrames | `astroml.validation.leakage` |
| `TemporalSplitter` | config-driven wrapper that dispatches to the functions above | `astroml.training.temporal_split` |

## Two modes

**Cutoff mode** (pass `cutoff`). A row or edge goes to training when its timestamp is
strictly less than the cutoff. Everything else goes to test. `train_ratio` is ignored.

**Ratio mode** (default). Rows or edges are sorted by timestamp and split at
`int(n * train_ratio)`. `train_ratio` must be strictly between 0 and 1, otherwise a
`ValueError` is raised.

## Overlap rule

The split is clean only when the largest training timestamp is strictly less than the
smallest test timestamp. `validate_temporal_split` and the graph split both enforce this and
raise `LeakageError` when it fails.

In ratio mode this matters when timestamps are tied across the split index. If the last
training row and the first test row have the same timestamp, the split is rejected with
`LeakageError`. The split is not adjusted automatically. Use cutoff mode with a timestamp
boundary, or de-duplicate or re-bucket the timestamps before splitting.

## Empty partitions

- An empty training or test partition emits a `UserWarning`. This usually means the cutoff is
  before or after every timestamp.
- `validate_temporal_split` returns `True` when either partition is empty, because an empty
  partition cannot overlap.
- A missing time column raises `ValueError`.

## Example

```python
from astroml.validation.leakage import temporal_train_test_split, validate_temporal_split

train, test = temporal_train_test_split(df, "timestamp", cutoff="2026-06-01")
validate_temporal_split(train, test, "timestamp")  # True, or LeakageError on overlap
```
