# Feature Version Compatibility Rules (v1)

This page defines how feature **versions** behave in the v1 feature store
(`astroml.features.feature_store.FeatureStore`): what a version is, which
version a read or write touches, what format stored values use, and how fresh a
read is guaranteed to be.

Everything here runs with the default local setup: SQLite metadata, Parquet
values and the in-memory online store. Redis, PostgreSQL and other optional
services are not required.

Each rule is pinned by a test in
[`tests/features/test_feature_version_compatibility.py`](../tests/features/test_feature_version_compatibility.py).
If the behaviour changes, update this page and those tests in the same PR.

---

## 1. Version identity

| Rule | Detail |
| --- | --- |
| A feature version is identified by its **feature ID**: `<name>_v<version>` | `FeatureDefinition(name="tx_velocity", version=2).feature_id == "tx_velocity_v2"` |
| Versions are positive integers | `version` must be `>= 1`; `version=0` or lower raises `ValueError`. |
| Every version is a separate feature | `tx_velocity_v1` and `tx_velocity_v2` have their own definition row and their own values file. |

Versions are plain integers, not semantic versions. There is no "minor" version
that can be read in place of another. Two versions either share a feature ID or
they don't.

## 2. Reads never cross versions

- A read returns values stored under **exactly** the requested feature ID.
- If the requested version is registered but has no stored values, the read
  returns `None`. It does **not** fall back to an older or newer version.
- If the requested version is not registered, the read returns `None`.

```python
store.get_feature("tx_velocity_v2")   # only v2 values, or None
```

Callers must treat `None` as "this version has not been materialised yet" and
must not assume another version's values are a substitute.

## 3. A bare name means v1, not "latest"

`get_feature()` and `store_feature()` resolve their first argument like this:

1. `"<name>_v1"`, if such a definition exists;
2. otherwise the argument itself, as a full feature ID.

Therefore:

| Call | Resolves to |
| --- | --- |
| `get_feature("tx_velocity")` | `tx_velocity_v1`, **even if `tx_velocity_v2` exists** |
| `get_feature("tx_velocity_v2")` | `tx_velocity_v2` |
| `store_feature("tx_velocity", df)` | writes `tx_velocity_v1` |
| `store_feature("tx_velocity_v2", df)` | writes `tx_velocity_v2`, if it is registered (see rule 4) |

There is no implicit "latest version" lookup. To read or write any version other
than 1, pass its full feature ID. Pin the full feature ID in training and
inference configs so that registering a new version never changes what an
existing job reads.

## 4. Writing a version requires a registered definition

- Writes for versions `>= 2` must target a **registered** definition, using the
  full feature ID.
- Register the new version before its first write:

  ```python
  from astroml.features.feature_store import FeatureDefinition, FeatureType

  store.storage.store_feature_definition(
      FeatureDefinition(
          name="tx_velocity",
          description="Velocity with 7-day window",
          feature_type=FeatureType.NUMERIC,
          version=2,
      )
  )
  store.store_feature("tx_velocity_v2", values, auto_register=False)
  ```

- **Use `auto_register=False` for versioned writes.** With the default
  `auto_register=True`, writing to an unregistered `tx_velocity_v2` does not
  fail. Instead it registers a **new, unrelated feature** named `tx_velocity_v2`
  at version 1 (feature ID `tx_velocity_v2_v1`). With `auto_register=False` the
  same call raises `ValueError("Feature 'tx_velocity_v2' not found")` and nothing
  is written.

### When to create a new version

Create a new version, rather than overwriting the current one, whenever values
computed before and after the change are **not interchangeable** for a model:

| Change | New version? |
| --- | --- |
| Computation code changes (`code_hash` in `FeatureVersionManager`) | **Yes** |
| Parameters change (window size, thresholds; `parameters_hash`) | **Yes** |
| Input data schema changes (`data_hash`) | **Yes** |
| Output dtype or meaning changes | **Yes** |
| Description, tags, owner or other metadata only | No |
| Recomputing the same definition on newer data (a refresh) | No: overwrite the same version |

`FeatureVersionManager` (see [Feature Versioning](FEATURE_STORE.md#feature-versioning))
records these hashes and the status lifecycle (`draft` → `pending` → `approved` →
`deployed` → `deprecated` → `archived`). It does not enforce them on writes; following this
table is the author's responsibility.

## 5. Storage format and write semantics

| Aspect | Guarantee |
| --- | --- |
| Location | `<storage_path>/data/<feature_id>.parquet`, one file per version |
| Format | Parquet, written with `DataFrame.to_parquet(index=True)`; the index is the entity ID |
| Write semantics | **Replace.** Each write overwrites that version's file; the last write wins. There is no append or merge. |
| Other versions | A write touches only its own feature ID. Other versions are never modified. |
| Validation | With `validate_schema=True` (the default), values are checked against `FEATURE_VALUE_SCHEMA` (`entity_id: str`, `value: float`, `timestamp: datetime`, at least one row). Every issue is reported as a **warning** in the returned `ValidationResult`, and the write still happens, including for an empty frame. Callers must read `result.issues` themselves. `dry_run=True` validates and writes nothing. |
| Point-in-time | Not supported for stored values in v1: the `timestamp` argument of `get_feature()` is accepted but ignored. Use the offline store (`get_historical_features`) for point-in-time reads. |

## 5a. Source snapshot lineage

Every write creates one feature-batch record in SQLite. Pass an explicit source
snapshot with `source_snapshot`; `snapshot_time` is accepted as an alias.

```python
store.store_feature(
    "tx_velocity",
    values,
    validate_schema=False,
    source_snapshot="snapshot-2024-01-08",
)

batches = store.storage.get_feature_batches("tx_velocity_v1")
latest = store.storage.get_feature_source_snapshot("tx_velocity_v1")
```

The source snapshot is stored in the batch metadata and in the DataFrame
metadata. An empty snapshot identifier is rejected and no values or batch
record are written. For calls that omit the argument, the store falls back to
the maximum `timestamp` column when present, otherwise the write time. V1
callers should always pass the explicit snapshot they computed; this makes
lineage reproducible and avoids relying on the fallback.

## 6. Freshness guarantees

| Read path | Guarantee |
| --- | --- |
| `get_feature()` after a `store_feature()` **in the same `FeatureStore` instance** | Read-your-writes: the write evicts that version's cache entry, so the next read loads the new values. |
| `get_feature()` when **another process or instance** wrote the values | May be stale for up to `cache_ttl_seconds` (default **900 s**, `cache.ttl_seconds` in `config/feature_store.yaml`). Use `use_cache=False` or `clear_cache()` when you need the latest file. |
| Online store (`write_online_features` / `get_online_features`) | A value is served until its TTL expires, then dropped. TTL is `ttl_seconds` per write, or the store default (in-memory: **86 400 s**). `ttl_seconds=0` means the value never expires. |
| Feature metadata (definitions) | A definition is cached per `FeatureStore` instance once it has been resolved. Newly registered versions are found on their first read. Call `clear_cache()` after changing an already-resolved definition from another process. |

## 7. Unsupported in v1

These are outside the supported boundary. Don't rely on them:

- Resolving "latest" or a version range. Always pass an exact feature ID.
- Reading one version's values through another version's ID, or any automatic
  migration between versions.
- Appending or merging into an existing version's values.
- Point-in-time reads from `get_feature()`.
- Cross-process cache invalidation. Staleness is bounded only by the TTL.

## Checklist for shipping a new feature version

1. Register `FeatureDefinition(name=..., version=N)`.
2. Write values with `store_feature("<name>_vN", values, auto_register=False)`.
3. Point consumers at `"<name>_vN"` explicitly. Readers using the bare name stay
   on v1.
4. Keep the previous version's values until no consumer reads them. Writes to
   `vN` never touch `vN-1`.
