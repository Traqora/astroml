"""Unit tests for deduplication utilities.

These tests intentionally import the dedupe submodule through the validation
package surface. The validation package must therefore avoid eager imports of
unrelated modules so this file remains stable under parallel collection.

Issue #204 — flakiness fix:
- Every test method creates a **fresh** Deduplicator instance via the
  `deduplicator` fixture so there is zero shared state between tests.
- `@pytest.mark.xdist_group("dedupe")` keeps all tests in this module on the
  same worker when pytest-xdist is active, avoiding any race on module-level
  imports that could surface intermittently on slow runners.
"""

import pytest

from astroml.validation import dedupe


def _tx(
    tx_id: str,
    payload: str = "test",
    timestamp: str = "2024-01-01",
):
    return {"id": tx_id, "payload": payload, "timestamp": timestamp}


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def deduplicator():
    """Fresh Deduplicator for each test — no shared state."""
    return dedupe.Deduplicator()


@pytest.fixture()
def tracking_deduplicator():
    """Fresh Deduplicator with conflict tracking enabled."""
    return dedupe.Deduplicator(track_conflicts=True)


# ── TestDeduplicator ──────────────────────────────────────────────────────────


@pytest.mark.xdist_group("dedupe")
class TestDeduplicator:
    """Tests for Deduplicator class."""

    def test_add_unique_transaction(self, deduplicator):
        """Should add unique transaction."""
        tx = _tx("1")
        result = deduplicator.add(tx)
        assert result is True
        assert len(deduplicator.seen_hashes) == 1

    def test_add_duplicate_transaction(self, deduplicator):
        """Should reject duplicate transaction."""
        tx = _tx("1")
        deduplicator.add(tx)
        result = deduplicator.add(tx)
        assert result is False

    def test_check_duplicate(self, deduplicator):
        """Should check for duplicates without adding."""
        tx = _tx("1")
        assert deduplicator.check(tx) is False
        deduplicator.add(tx)
        assert deduplicator.check(tx) is True

    def test_process_batch(self, deduplicator):
        """Should process batch and separate duplicates."""
        txs = [
            _tx("1", payload="test1"),
            _tx("2", payload="test2", timestamp="2024-01-02"),
            _tx("1", payload="test1"),  # duplicate
        ]
        result = deduplicator.process(txs)
        assert len(result.unique) == 2
        assert len(result.duplicates) == 1

    def test_filter_unique(self, deduplicator):
        """Should filter and return unique transactions."""
        txs = [
            _tx("1", payload="test1"),
            _tx("1", payload="test1"),
            _tx("2", payload="test2", timestamp="2024-01-02"),
        ]
        unique = deduplicator.filter_duplicates(txs, return_unique=True)
        assert len(unique) == 2

    def test_filter_duplicates_only(self, deduplicator):
        """Should filter and return only duplicates."""
        txs = [
            _tx("1", payload="test1"),
            _tx("1", payload="test1"),
            _tx("2", payload="test2", timestamp="2024-01-02"),
        ]
        duplicates = deduplicator.filter_duplicates(txs, return_unique=False)
        assert len(duplicates) == 1

    def test_reset(self, deduplicator):
        """Should clear all state — no bleed into subsequent tests."""
        tx = _tx("1")
        deduplicator.add(tx)
        deduplicator.reset()
        assert len(deduplicator.seen_hashes) == 0

    def test_conflict_tracking(self, tracking_deduplicator):
        """Should track conflict records."""
        tx = _tx("1")
        tracking_deduplicator.add(tx)
        tracking_deduplicator.add(tx)  # duplicate
        assert len(tracking_deduplicator.conflicts) == 1
        assert tracking_deduplicator.conflicts[0].conflict_type == dedupe.ConflictType.DUPLICATE

    def test_independent_instances_do_not_share_state(self):
        """Two Deduplicator instances must never share seen_hashes (regression for #204)."""
        d1 = dedupe.Deduplicator()
        d2 = dedupe.Deduplicator()
        tx = _tx("x")
        d1.add(tx)
        # d2 is brand-new — must not see d1's hash
        assert d2.check(tx) is False, "Deduplicator instances must not share state"
        assert len(d2.seen_hashes) == 0

    def test_fresh_instances_do_not_share_state(self):
        """A new Deduplicator instance must start with an empty seen set."""
        first = dedupe.Deduplicator()
        second = dedupe.Deduplicator()
        tx = _tx("shared")

        assert first.add(tx) is True
        assert second.check(tx) is False
        assert second.add(tx) is True


# ── TestDeduplicate (convenience function) ────────────────────────────────────


@pytest.mark.xdist_group("dedupe")
class TestDeduplicate:
    """Tests for deduplicate convenience function."""

    def test_deduplicate_function(self):
        """Should deduplicate transactions."""
        txs = [
            _tx("1", payload="test1"),
            _tx("2", payload="test2", timestamp="2024-01-02"),
            _tx("1", payload="test1"),
        ]
        result = dedupe.deduplicate(txs)
        assert len(result.unique) == 2
        assert len(result.duplicates) == 1

    def test_deduplicate_empty_list(self):
        """Should handle an empty input without error."""
        result = dedupe.deduplicate([])
        assert len(result.unique) == 0
        assert len(result.duplicates) == 0

    def test_deduplicate_all_unique(self):
        """Should return all items when none are duplicates."""
        txs = [{"id": str(i), "payload": f"p{i}", "timestamp": "2024-01-01"} for i in range(5)]
        result = dedupe.deduplicate(txs)
        assert len(result.unique) == 5
        assert len(result.duplicates) == 0


# ── Boundary / invalid-input cases ─────────────────────────────────────────────


@pytest.mark.xdist_group("dedupe")
class TestDeduplicatorBoundaries:
    """Boundary and invalid-input coverage for Deduplicator."""

    def test_custom_hash_fields_change_what_counts_as_duplicate(self):
        """Transactions differing only outside hash_fields must still collide."""
        dedup = dedupe.Deduplicator(hash_fields={"id"})
        tx1 = _tx("1", payload="first")
        tx2 = _tx("1", payload="completely different")

        assert dedup.add(tx1) is True
        # Same id, different payload — but payload isn't part of hash_fields.
        assert dedup.add(tx2) is False

    def test_transaction_missing_hash_fields_does_not_raise(self):
        """A transaction missing one or more hash_fields hashes deterministically
        instead of raising, since compute_transaction_hash only includes
        fields that are actually present."""
        dedup = dedupe.Deduplicator()
        incomplete = {"id": "1"}  # missing payload/timestamp
        assert dedup.add(incomplete) is True
        assert dedup.check(incomplete) is True

    def test_empty_transaction_is_handled(self):
        """An empty transaction dict must not raise and is treated as a
        valid (if degenerate) single value to deduplicate against."""
        dedup = dedupe.Deduplicator()
        assert dedup.add({}) is True
        assert dedup.add({}) is False

    def test_conflicts_not_tracked_when_disabled(self):
        """track_conflicts=False must never populate the conflicts list,
        even though duplicates are still correctly rejected."""
        dedup = dedupe.Deduplicator(track_conflicts=False)
        tx = _tx("1")
        assert dedup.add(tx) is True
        assert dedup.add(tx) is False
        assert dedup.conflicts == []

    def test_process_respects_track_conflicts_disabled(self):
        """process() must not record conflicts when tracking is disabled,
        while still correctly splitting unique vs. duplicate transactions."""
        dedup = dedupe.Deduplicator(track_conflicts=False)
        txs = [_tx("1"), _tx("1")]
        result = dedup.process(txs)
        assert len(result.unique) == 1
        assert len(result.duplicates) == 1
        assert dedup.conflicts == []

    def test_conflict_records_source(self):
        """A conflict raised via a given source must carry that source."""
        dedup = dedupe.Deduplicator(track_conflicts=True)
        tx = _tx("1")
        dedup.add(tx, source="batch-import")
        dedup.add(tx, source="batch-import")
        assert dedup.conflicts[0].source == "batch-import"
        assert dedup.conflicts[0].transaction_id == "1"
        assert dedup.conflicts[0].conflict_type == dedupe.ConflictType.DUPLICATE

    def test_seen_hashes_property_returns_a_copy(self):
        """Mutating the returned seen_hashes set must not affect internal state."""
        dedup = dedupe.Deduplicator()
        dedup.add(_tx("1"))
        snapshot = dedup.seen_hashes
        snapshot.add("not-a-real-hash")
        assert "not-a-real-hash" not in dedup.seen_hashes

    def test_conflicts_property_returns_a_copy(self):
        """Mutating the returned conflicts list must not affect internal state."""
        dedup = dedupe.Deduplicator(track_conflicts=True)
        tx = _tx("1")
        dedup.add(tx)
        dedup.add(tx)
        snapshot = dedup.conflicts
        snapshot.clear()
        assert len(dedup.conflicts) == 1

    def test_reset_clears_conflicts_as_well_as_hashes(self):
        """reset() must clear tracked conflicts, not just seen hashes."""
        dedup = dedupe.Deduplicator(track_conflicts=True)
        tx = _tx("1")
        dedup.add(tx)
        dedup.add(tx)
        assert len(dedup.conflicts) == 1
        dedup.reset()
        assert len(dedup.conflicts) == 0
        assert len(dedup.seen_hashes) == 0

    def test_process_empty_batch(self):
        """process() on an empty list must return an empty result, not raise."""
        dedup = dedupe.Deduplicator()
        result = dedup.process([])
        assert result.unique == []
        assert result.duplicates == []
        assert result.hashes == set()

    def test_conflict_record_defaults_timestamp_when_falsy(self):
        """ConflictRecord must fill in a timestamp when constructed with an
        empty string, rather than leaving it blank."""
        record = dedupe.ConflictRecord(
            transaction_id="1",
            hash="deadbeef",
            conflict_type=dedupe.ConflictType.DUPLICATE,
            timestamp="",
        )
        assert record.timestamp != ""
        assert record.timestamp.endswith("Z")
