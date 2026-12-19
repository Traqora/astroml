"""Ledger-range query support: indexes and inclusive boundaries (#1140).

The repository layer promises inclusive ``[start, end]`` ledger ranges. These
tests pin both halves of that promise: the schema carries an index that serves
the range *and* the ordering of each supported read, and the reads return
exactly the rows inside the bounds -- including both endpoints, a single
ledger, and an inverted (empty) range.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from astroml.db.models import Base, Ledger, ProcessedLedger, Transaction
from astroml.db.repositories import (
    LedgerRepository,
    ProcessedLedgerRepository,
    TransactionRepository,
)


@pytest.fixture()
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture()
def session(engine):
    db = sessionmaker(bind=engine, autoflush=False)()
    yield db
    db.rollback()
    db.close()


def _index_columns(engine, table: str, name: str) -> list[str]:
    for index in inspect(engine).get_indexes(table):
        if index["name"] == name:
            return list(index["column_names"])
    raise AssertionError(f"index {name} not found on {table}")


class TestLedgerRangeIndexes:
    def test_transactions_range_order_index_exists(self, engine):
        assert _index_columns(
            engine, "transactions", "ix_transactions_ledger_sequence_created_at"
        ) == ["ledger_sequence", "created_at"]

    def test_processed_ledgers_status_order_index_exists(self, engine):
        assert _index_columns(
            engine, "processed_ledgers", "ix_processed_ledgers_status_ledger_sequence"
        ) == ["status", "ledger_sequence"]

    def test_transaction_range_query_uses_the_composite_index(self, session):
        plan = session.execute(
            text(
                "EXPLAIN QUERY PLAN "
                "SELECT * FROM transactions "
                "WHERE ledger_sequence BETWEEN :start AND :end "
                "ORDER BY ledger_sequence, created_at"
            ),
            {"start": 2, "end": 4},
        ).all()
        rendered = " ".join(str(row[-1]) for row in plan)
        assert "ix_transactions_ledger_sequence_created_at" in rendered
        assert "TEMP B-TREE" not in rendered.upper()


class TestLedgerRangeBoundaries:
    def _seed_transactions(self, session):
        repo = TransactionRepository(session)
        base = datetime(2024, 1, 1, tzinfo=timezone.utc)
        for ledger in range(1, 6):
            repo.save(
                Transaction(
                    hash=f"tx{ledger}",
                    ledger_sequence=ledger,
                    source_account="GABC",
                    created_at=base + timedelta(hours=ledger),
                    fee=100,
                    operation_count=1,
                    successful=True,
                )
            )
        session.flush()

    def test_range_includes_both_endpoints(self, session):
        self._seed_transactions(session)
        rows = TransactionRepository(session).get_by_ledger_range(2, 4)
        assert [row.ledger_sequence for row in rows] == [2, 3, 4]

    def test_single_ledger_range(self, session):
        self._seed_transactions(session)
        rows = TransactionRepository(session).get_by_ledger_range(3, 3)
        assert [row.ledger_sequence for row in rows] == [3]

    def test_inverted_range_is_empty(self, session):
        self._seed_transactions(session)
        assert TransactionRepository(session).get_by_ledger_range(4, 2) == []

    def test_ledger_repository_range_includes_both_endpoints(self, session):
        repo = LedgerRepository(session)
        for sequence in range(1, 6):
            repo.save(
                Ledger(
                    sequence=sequence,
                    hash=f"hash{sequence:064d}",
                    closed_at=datetime(2024, 1, sequence, tzinfo=timezone.utc),
                )
            )
        session.flush()
        assert [row.sequence for row in repo.get_by_range(2, 4)] == [2, 3, 4]
        assert repo.get_by_range(4, 2) == []

    def test_status_lookup_is_ordered_by_ledger(self, session):
        repo = ProcessedLedgerRepository(session)
        for sequence in (5, 1, 3):
            repo.save(ProcessedLedger(ledger_sequence=sequence, source="test", status="pending"))
        repo.save(ProcessedLedger(ledger_sequence=2, source="test", status="completed"))
        session.flush()

        assert [row.ledger_sequence for row in repo.get_by_status("pending")] == [1, 3, 5]
