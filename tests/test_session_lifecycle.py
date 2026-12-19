"""Session lifecycle on success and error paths (#1142).

``session_scope`` and ``unit_of_work`` must leave nothing open, whatever
happens inside the block: commit on success, rollback on failure, close
always -- including when the rollback itself fails.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from astroml.db.models import Base, Ledger
from astroml.db.session import session_scope
from astroml.db.unit_of_work import UnitOfWork, unit_of_work


class RecordingSession:
    """Records the lifecycle calls a real session would receive."""

    def __init__(self, fail_commit=False, fail_rollback=False, fail_close=False):
        self.events: list[str] = []
        self.fail_commit = fail_commit
        self.fail_rollback = fail_rollback
        self.fail_close = fail_close

    def commit(self):
        self.events.append("commit")
        if self.fail_commit:
            raise RuntimeError("commit failed")

    def rollback(self):
        self.events.append("rollback")
        if self.fail_rollback:
            raise RuntimeError("rollback failed")

    def close(self):
        self.events.append("close")
        if self.fail_close:
            raise RuntimeError("close failed")


class TestSessionScope:
    def test_success_commits_then_closes(self):
        session = RecordingSession()
        with session_scope(lambda: session):
            pass
        assert session.events == ["commit", "close"]

    def test_error_rolls_back_then_closes_and_reraises(self):
        session = RecordingSession()
        with pytest.raises(ValueError, match="boom"):
            with session_scope(lambda: session):
                raise ValueError("boom")
        assert session.events == ["rollback", "close"]

    def test_failed_commit_is_rolled_back_and_closed(self):
        session = RecordingSession(fail_commit=True)
        with pytest.raises(RuntimeError, match="commit failed"):
            with session_scope(lambda: session):
                pass
        assert session.events == ["commit", "rollback", "close"]

    def test_failed_rollback_does_not_mask_the_original_error(self):
        session = RecordingSession(fail_rollback=True)
        with pytest.raises(ValueError, match="original"):
            with session_scope(lambda: session):
                raise ValueError("original")
        # close still ran after the rollback failure
        assert session.events == ["rollback", "close"]

    def test_real_session_commits_and_rolls_back(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine)

        with session_scope(factory) as session:
            session.add(
                Ledger(
                    sequence=1,
                    hash="a" * 64,
                    closed_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
                )
            )

        with pytest.raises(RuntimeError):
            with session_scope(factory) as session:
                session.add(
                    Ledger(
                        sequence=2,
                        hash="b" * 64,
                        closed_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
                    )
                )
                raise RuntimeError("after the write")

        with factory() as check:
            assert [row.sequence for row in check.query(Ledger)] == [1]
        engine.dispose()


class TestUnitOfWorkLifecycle:
    def test_non_domain_error_still_rolls_back(self):
        session = RecordingSession()
        with pytest.raises(ValueError):
            with unit_of_work(session):
                raise ValueError("not an AstroMLError")
        assert session.events == ["rollback", "close"]

    def test_commit_failure_rolls_back_and_closes(self):
        session = RecordingSession(fail_commit=True)
        with pytest.raises(RuntimeError, match="commit failed"):
            with unit_of_work(session):
                pass
        assert session.events == ["commit", "rollback", "close"]

    def test_exit_closes_even_when_rollback_fails(self):
        session = RecordingSession(fail_rollback=True)
        with pytest.raises(ValueError, match="boom"):
            with UnitOfWork(session):
                raise ValueError("boom")
        assert session.events == ["rollback", "close"]
