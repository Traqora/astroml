# Issue #925: 1M-edge memory profile

## Problem / opportunity

Establish a reproducible memory profile for a workload representing 1 million
edges, focused on the ingestion path in `astroml/ingestion/service.py`. Use the
profile to characterize peak memory and identify whether memory use is bounded
or grows with the amount of data being ingested.

The ingestion service operates on ledgers, while this task is scoped in edges.
The benchmark should state how its 1-million-edge workload maps to ledger input
and callback payloads so the result is interpretable and repeatable.

## Scope

- Profile the relevant ingestion flow in `astroml/ingestion/service.py` at the
  stated workload scale.
- Record the workload setup, measurement method, and observed peak memory.
- Identify memory growth attributable to the service separately from memory
  retained by caller-provided fetch or process callbacks.
- Keep any implementation or test changes focused on findings directly related
  to this profile.

No numeric peak-memory limit or benchmark fixture is specified in the supplied
issue description; establish and report measurements without inventing a
threshold.

## Why it matters

The profile improves confidence that the ingestion pipeline can handle large
workloads reliably, and provides evidence for future scalability decisions.
It supports the README pipeline and contributor standards around complexity,
structured logging, typed APIs, and focused tests.

## Contributor guardrails

- Keep new functions at or below the soft cyclomatic complexity target of 10;
  CI's hard limit is 15.
- Use the structured logger from `astroml.utils.logging` for operational
  diagnostics; avoid `print()` in library code.
- Fully annotate public API signatures and follow existing ingestion patterns.
- Add or update focused tests only for behavior introduced or fixed by this
  work.
- Follow `CONTRIBUTING.md` for formatting, lint, and type-check expectations.
