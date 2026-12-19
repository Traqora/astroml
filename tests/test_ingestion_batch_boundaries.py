"""Transaction boundaries for ingestion batches (#1141).

A flush is one transaction. These tests pin the three boundaries that matter:

* every chunk commits, so completed chunks survive a later failure;
* a failing chunk is rolled back and the error propagates;
* buffered-but-unflushed models are discarded when the surrounding block
  raises, instead of being committed by the exit path.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from astroml.db.models import Base, Ledger
from astroml.ingestion.batch import BatchBuffer, batch_upsert, chunked_merge


@pytest.fixture()
def session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine, autoflush=False)()
    yield db
    db.close()
    engine.dispose()


def _ledger(sequence: int) -> Ledger:
    return Ledger(
        sequence=sequence,
        hash=f"hash{sequence:060d}",
        closed_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )


class _FailingCommitSession:
    """Minimal session whose commit always fails, recording the boundary."""

    def __init__(self) -> None:
        self.merged: list[object] = []
        self.commits = 0
        self.rollbacks = 0

    def merge(self, model):
        self.merged.append(model)
        return model

    def commit(self):
        self.commits += 1
        raise RuntimeError("commit failed")

    def rollback(self):
        self.rollbacks += 1


def test_successful_with_block_commits_every_model(session):
    with chunked_merge(session, chunk_size=2) as buffer:
        for sequence in range(1, 6):
            buffer.add(_ledger(sequence))

    assert session.query(Ledger).count() == 5


def test_error_in_with_block_discards_unflushed_models(session):
    with pytest.raises(RuntimeError, match="caller failed"):
        with chunked_merge(session, chunk_size=10) as buffer:
            buffer.add(_ledger(1))
            raise RuntimeError("caller failed")

    # Without the boundary this row was flushed from the exit path.
    assert session.query(Ledger).count() == 0


def test_completed_chunks_survive_a_later_error(session):
    with pytest.raises(RuntimeError):
        with chunked_merge(session, chunk_size=2) as buffer:
            buffer.add(_ledger(1))
            buffer.add(_ledger(2))  # first chunk commits
            buffer.add(_ledger(3))  # still buffered
            raise RuntimeError("caller failed")

    # The committed chunk is durable; only the open chunk is rolled back.
    assert [row.sequence for row in session.query(Ledger).order_by(Ledger.sequence)] == [1, 2]


def test_failed_commit_is_rolled_back_and_raised():
    session = _FailingCommitSession()
    buffer = BatchBuffer(session, chunk_size=1)

    with pytest.raises(RuntimeError, match="commit failed"):
        buffer.add(object())

    assert session.commits == 1
    assert session.rollbacks == 1
    assert buffer.pending == 0


def test_buffer_exit_on_error_does_not_flush(session):
    with pytest.raises(ValueError):
        with BatchBuffer(session, chunk_size=10) as buffer:
            buffer.add(_ledger(1))
            raise ValueError("boom")

    assert session.query(Ledger).count() == 0


def test_batch_upsert_returns_every_written_model(session):
    assert batch_upsert(session, [_ledger(i) for i in range(1, 6)], chunk_size=2) == 5
    assert session.query(Ledger).count() == 5
