# Issue #912: Graph snapshot cache invalidation

## Scope

Verify that invalidating the graph-snapshot cache makes updated graph data
visible to callers of `window_snapshot` in `astroml/features/graph/snapshot.py`.

## Regression covered

`window_snapshot` is cached. The regression test changes an edge without
changing the input list's size, confirms the cached result remains until
invalidation, then invalidates the `GRAPH_SNAPSHOT` namespace and confirms the
next call recomputes from the updated edge list.

## Validation

Run the focused test with:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q --confcutdir=tests/features/graph \
  tests/features/graph/test_snapshot_cache_invalidation.py
```
