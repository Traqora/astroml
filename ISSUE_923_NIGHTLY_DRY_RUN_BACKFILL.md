# Issue #923: Nightly dry-run backfill

## Problem / opportunity

Add a safe dry-run mode for the nightly backfill workflow. Operators need to
check the work a backfill would perform before allowing it to change persisted
data.

## Scope

- Relevant area: `astroml/db/session.py`.
- Keep the change focused on database-session behavior needed by a nightly
  backfill dry run.
- Do not add a scheduler or redesign the backfill pipeline.

## Expected behavior

- A dry run follows the same selection and validation path as the corresponding
  backfill, but does not persist backfill changes.
- Normal backfill behavior remains unchanged when dry-run mode is not enabled.
- Session and transaction cleanup is reliable on success and failure.
- Operational logs identify the dry-run outcome without exposing database
  credentials or other sensitive values.

## Contribution requirements

- Keep new functions at or below the CONTRIBUTING.md soft complexity target of
  10 where practical; do not exceed the hard limit of 15.
- Use typed public APIs and the repository's structured logging conventions.
- Add focused tests covering that dry-run mode does not persist changes and
  that regular backfill behavior is unaffected.

## Acceptance criteria

- The dry-run behavior can be invoked explicitly and is distinguishable from a
  real backfill in logs or its result.
- A dry run leaves persistent database state unchanged.
- Session resources are closed and transactions are handled correctly when
  the dry run succeeds or raises an error.
- Tests cover both dry-run and normal execution paths.
- The change passes the relevant tests and repository lint/type checks.
