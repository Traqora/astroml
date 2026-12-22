# Database backup and restore requirements

This document defines what a v1 AstroML deployment must provide to be able to
recover its database, how the shipped backup service maps onto those
requirements, and how a restore is verified. It complements the operational
runbook in [`runbooks/`](runbooks/) and the disaster-recovery drill test in
`tests/docs/test_disaster_recovery_drill_runbook.py`.

The database is the system of record: ingestion state, normalized
transactions, graph mirror tables and the model registry all live in
PostgreSQL. Losing it without a verified backup means re-ingesting from
Horizon and losing registry history.

## Scope

Covered:

- The PostgreSQL database configured through `ASTROML_DATABASE_URL` (or
  `config/database.yaml`).
- The backup metadata the restore path needs (one JSON record per backup).
- Encryption keys, which are **not** stored inside the backup.

Not covered by the v1 backup service:

- Continuous WAL archiving / point-in-time recovery. v1 takes full logical
  dumps; the best achievable RPO is the backup interval.
- Cross-region replication and automatic failover.
- Object storage lifecycle rules. S3/GCS upload is supported by the service
  configuration, but retention at the bucket is the operator's policy.

## Recovery objectives

These are the v1 targets an operator must plan against:

| Objective | v1 target | Consequence |
| --- | --- | --- |
| RPO (maximum data loss) | 24 hours | A backup must complete at least daily. Lower RPO requires running the backup more often or adding WAL archiving. |
| RTO (time to restore) | 4 hours for a database that fits the deployment's normal disk size | Restore is a full `psql` replay; it must be rehearsed, not estimated. |
| Retention | 30 days by default | Old backups are pruned after the retention window. |

A deployment whose stated RPO/RTO differs must record the difference in its
own runbook; the defaults above are the documented v1 baseline.

## What must be backed up

1. **The database** -- a logical dump (`pg_dump`, plain SQL, gzip-compressed
   by the service).
2. **Backup metadata** -- the JSON records written next to the backup. A
   dump without its metadata cannot be restored by `RestoreService`, because
   the metadata is what maps a `backup_id` to its storage path, type,
   checksum and encryption flag.
3. **The encryption key** -- kept in a secret manager, separately from the
   backups. A lost key makes every encrypted backup unrestorable.
4. **Model artifacts** -- optional for database recovery, but required to
   serve a restored registry entry. `BackupType.FULL` pairs a database dump
   with the artifact archive under one shared base id.

## Backup requirements

- **Schedule:** at least once every 24 hours (`schedule_interval_hours`), and
  before every migration or manual schema change.
- **Encryption:** at rest, using a Fernet key. Set `BACKUP_ENCRYPTION_KEY`
  (preferred) or fall back to a derived key from `SECRET_KEY`. Backups are
  written in plaintext when neither is set; that is only acceptable for a
  throwaway development database.
- **Verification:** every backup is checksum-verified after creation
  (`verify_after_backup=True`). An unverified backup is not a backup.
- **Off-host storage:** a copy outside the database host. Local-only backups
  disappear with the machine they were meant to protect against.
- **Retention:** at least 30 days (`retention_days`) and at least 10
  successful backups (`max_backups`), so a corruption discovered late still
  has a clean generation to restore.
- **Naming:** backups use the generated `db_<timestamp>` id (or an explicit
  id for orchestrated full backups); metadata is stored under
  `metadata/<backup_id>.json`.

## Configuration

`astroml.backup.BackupConfig` carries the settings:

| Field | Default | Meaning |
| --- | --- | --- |
| `database_url` | required | PostgreSQL URL to dump / restore. |
| `database_name` | required | Database name used when the URL does not carry one. |
| `storage_backend` | `local` | `local`, `s3` or `gcs`. |
| `local_backup_dir` | `/tmp/backups` | Root for dumps, artifacts and metadata. |
| `s3_bucket` / `gcs_bucket` | `None` | Destination when the backend is not local. |
| `retention_days` | `30` | Age after which backups may be pruned. |
| `max_backups` | `10` | Minimum number of backups kept regardless of age policy. |
| `schedule_enabled` | `True` | Whether the scheduled job runs. |
| `schedule_interval_hours` | `24` | Backup cadence. |
| `verify_after_backup` | `True` | Verify checksum/integrity immediately. |
| `encryption_key` | `None` | Fernet key; falls back to the environment key. |

Environment variables read by the encryption layer:

- `BACKUP_ENCRYPTION_KEY` -- Fernet key (preferred).
- `SECRET_KEY` -- used to derive a key when the former is unset.

## Creating a backup

```python
from astroml.backup import BackupConfig, BackupService

service = BackupService(
    BackupConfig(database_url=url, database_name="astroml")
)
metadata = service.create_database_backup(description="pre-migration")
assert metadata.is_verified
```

The returned `BackupMetadata` records the id, size, checksum, storage path
and encryption flag. Keep it with the dump.

## Restoring

Preconditions:

1. The target PostgreSQL instance is reachable and has enough disk for the
   uncompressed dump.
2. The matching metadata JSON is present under `metadata/`.
3. The encryption key is available (backup encrypted).
4. The application is stopped, or at least not writing, during the restore.

Procedure:

1. Verify the backup first (`BackupVerifier.verify_backup`) against the
   checksum in the metadata.
2. Restore into a fresh database (`drop_existing=True` only when the
   existing database is expendable -- it is dropped and recreated):
   ```python
   from astroml.backup import RestoreService
   RestoreService(config).restore_database(backup_id, drop_existing=False)
   ```
3. Run `alembic current` and compare it with the revision the dump was taken
   at; run `alembic upgrade head` if the dump is older.
4. Start the application and run a read-only smoke check (counts for
   `ledgers`, `transactions`, `normalized_transactions`, and the registry).
5. Re-run the backup immediately after a successful restore so the next
   restore point is known-good.

## Failure cases an operator must expect

- **Checksum mismatch** -- the archive is corrupt or was modified in place.
  Discard it and restore the previous verified backup. Do not "try it anyway".
- **Wrong or missing encryption key** -- decryption raises
  `BackupEncryptionError`; the restore returns `False`. Find the key in the
  secret manager; never regenerate it, since a new key cannot read old dumps.
- **Missing metadata** -- `restore_database` logs the missing id and returns
  `False`. The dump alone is not addressable; restore it manually with
  `psql` if the SQL is trusted and unencrypted.
- **Wrong backup type** -- restoring a model-artifact backup as a database
  backup is rejected before touching the target database.
- **Disk exhaustion during restore** -- `psql` fails mid-replay. Drop the
  partially restored database and retry on a host with room; never leave the
  half-restored database serving traffic.
- **Restore into a database still receiving writes** -- undefined result.
  Stop ingestion and the API first.

## Verification expectations

A deployment is only compliant with these requirements when:

- a restore has been rehearsed end-to-end on a non-production database
  within the last 90 days;
- the rehearsed restore ran the post-restore smoke check above;
- the drill result (date, backup id, duration, revision, operator) is
  recorded in the deployment's runbook.

The `BackupVerifier` checks integrity; it cannot check that the dump is
*restorable*. Only a rehearsal does that.
