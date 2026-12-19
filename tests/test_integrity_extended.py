"""Additional focused tests for astroml.validation.integrity (#1412).

tests/test_integrity.py already covers IntegrityValidator.process,
verify_integrity, strict mode, check_integrity, and filter_valid_transactions
at a high level. This file fills in the gaps: the standalone
validate_transaction/check_duplicate/add_transaction methods, reset(),
the seen_hashes/conflicts properties, field_types validation, conflict
record contents, and hash_fields-scoped deduplication.
"""

from __future__ import annotations

from astroml.validation import integrity
from astroml.validation.dedupe import ConflictType


class TestStandaloneMethods:
    def test_validate_transaction_delegates_to_validator(self):
        v = integrity.IntegrityValidator(required_fields={"id"})
        result = v.validate_transaction({"id": "1"})
        assert result.is_valid is True

        invalid = v.validate_transaction({})
        assert invalid.is_valid is False

    def test_check_duplicate_without_adding(self):
        v = integrity.IntegrityValidator()
        tx = {"id": "1", "payload": "a"}

        assert v.check_duplicate(tx) is False
        v.add_transaction(tx)
        assert v.check_duplicate(tx) is True

    def test_add_transaction_returns_false_for_duplicate(self):
        v = integrity.IntegrityValidator()
        tx = {"id": "1", "payload": "a"}

        assert v.add_transaction(tx) is True
        assert v.add_transaction(tx) is False

    def test_add_transaction_propagates_source(self):
        v = integrity.IntegrityValidator()
        tx = {"id": "1", "payload": "a"}

        v.add_transaction(tx, source="feed-a")
        v.add_transaction(tx, source="feed-b")  # duplicate, tracked with source

        assert len(v.conflicts) == 1
        assert v.conflicts[0].source == "feed-b"


class TestResetAndProperties:
    def test_reset_clears_seen_hashes(self):
        v = integrity.IntegrityValidator()
        v.add_transaction({"id": "1", "payload": "a"})
        assert len(v.seen_hashes) == 1

        v.reset()
        assert len(v.seen_hashes) == 0

    def test_seen_hashes_is_a_copy(self):
        v = integrity.IntegrityValidator()
        v.add_transaction({"id": "1", "payload": "a"})

        snapshot = v.seen_hashes
        snapshot.add("fabricated-hash")

        assert "fabricated-hash" not in v.seen_hashes

    def test_conflicts_accumulate_across_add_transaction_calls(self):
        v = integrity.IntegrityValidator()
        tx = {"id": "1", "payload": "a"}
        v.add_transaction(tx)
        v.add_transaction(tx)
        v.add_transaction(tx)

        assert len(v.conflicts) == 2
        assert all(c.conflict_type == ConflictType.DUPLICATE for c in v.conflicts)


class TestFieldTypes:
    def test_field_types_mismatch_marks_transaction_corrupted(self):
        v = integrity.IntegrityValidator(
            required_fields={"id", "amount"}, field_types={"amount": float}
        )
        txs = [{"id": "1", "amount": "not-a-float"}]
        result = v.process(txs)

        assert result.is_valid is False
        assert len(result.corrupted) == 1

    def test_field_types_match_is_valid(self):
        v = integrity.IntegrityValidator(
            required_fields={"id", "amount"}, field_types={"amount": float}
        )
        txs = [{"id": "1", "amount": 10.5}]
        result = v.process(txs)

        assert result.is_valid is True
        assert len(result.valid) == 1


class TestProcessConflictRecords:
    def test_corrupted_transaction_produces_conflict_record(self):
        v = integrity.IntegrityValidator(required_fields={"id"})
        result = v.process([{}])  # missing id

        assert len(result.conflicts) == 1
        assert result.conflicts[0].conflict_type == ConflictType.CORRUPTED

    def test_duplicate_transaction_is_logged_on_the_deduplicator_not_the_result(self):
        # process()'s duplicate path logs through the internal deduplicator
        # (updating v.conflicts), unlike the corrupted path which appends
        # directly to result.conflicts. result.conflicts stays empty here;
        # v.conflicts is where a duplicate's conflict record actually lands.
        v = integrity.IntegrityValidator()
        tx = {"id": "1", "payload": "a"}
        result = v.process([tx, tx])

        assert result.conflicts == []
        assert len(v.conflicts) == 1
        assert v.conflicts[0].conflict_type == ConflictType.DUPLICATE

    def test_all_hashes_includes_valid_and_duplicate_hashes(self):
        v = integrity.IntegrityValidator()
        tx = {"id": "1", "payload": "a"}
        result = v.process([tx, tx])

        assert len(result.all_hashes) == 1  # same tx hashed once, shared by valid+dup

    def test_has_duplicates_property(self):
        v = integrity.IntegrityValidator()
        tx = {"id": "1", "payload": "a"}

        clean_result = v.process([tx])
        assert clean_result.has_duplicates is False

        v.reset()
        dup_result = v.process([tx, tx])
        assert dup_result.has_duplicates is True


class TestHashFieldsScoping:
    def test_hash_fields_restrict_what_counts_as_duplicate(self):
        # Only "id" contributes to the hash, so differing payloads with the
        # same id are still treated as duplicates.
        v = integrity.IntegrityValidator(hash_fields={"id"})
        txs = [
            {"id": "1", "payload": "a"},
            {"id": "1", "payload": "different-payload"},
        ]
        result = v.process(txs)

        assert len(result.valid) == 1
        assert len(result.duplicates) == 1


class TestConvenienceFunctionsWithOptions:
    def test_check_integrity_respects_required_fields(self):
        txs = [{"id": "1"}, {}]
        result = integrity.check_integrity(txs, required_fields={"id"})

        assert len(result.corrupted) == 1
        assert len(result.valid) == 1

    def test_filter_valid_transactions_respects_hash_fields(self):
        txs = [
            {"id": "1", "payload": "a"},
            {"id": "1", "payload": "b"},  # duplicate by id despite differing payload
        ]
        valid = integrity.filter_valid_transactions(txs, hash_fields={"id"})

        assert len(valid) == 1
