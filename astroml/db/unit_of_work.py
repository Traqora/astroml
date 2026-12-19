"""Unit of Work pattern for transaction management (issue #571)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy.orm import Session

from astroml.db.repositories import (
    AccountRepository,
    LedgerRepository,
    ProcessedLedgerRepository,
    TransactionRepository,
)

logger = logging.getLogger(__name__)


class UnitOfWork:
    def __init__(self, session: Session) -> None:
        self._session = session
        self._ledgers: LedgerRepository | None = None
        self._transactions: TransactionRepository | None = None
        self._accounts: AccountRepository | None = None
        self._processed_ledgers: ProcessedLedgerRepository | None = None

    @property
    def ledgers(self) -> LedgerRepository:
        if self._ledgers is None:
            self._ledgers = LedgerRepository(self._session)
        return self._ledgers

    @property
    def transactions(self) -> TransactionRepository:
        if self._transactions is None:
            self._transactions = TransactionRepository(self._session)
        return self._transactions

    @property
    def accounts(self) -> AccountRepository:
        if self._accounts is None:
            self._accounts = AccountRepository(self._session)
        return self._accounts

    @property
    def processed_ledgers(self) -> ProcessedLedgerRepository:
        if self._processed_ledgers is None:
            self._processed_ledgers = ProcessedLedgerRepository(self._session)
        return self._processed_ledgers

    def commit(self) -> None:
        self._session.commit()

    def rollback(self) -> None:
        self._session.rollback()

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> UnitOfWork:
        return self

    def __exit__(
        self, exc_type: type | None, _exc_val: Exception | None, _exc_tb: object | None
    ) -> None:
        try:
            if exc_type is not None:
                try:
                    self.rollback()
                except Exception:  # keep the original error, still close below
                    logger.exception("Unit of work rollback failed")
        finally:
            # Close even if the rollback itself raised (#1142).
            self.close()


@contextmanager
def unit_of_work(session: Session) -> Iterator[UnitOfWork]:
    """Yield a unit of work, committing on success and rolling back on error.

    Every exception rolls back -- not only :class:`AstroMLError` -- because
    any failure can leave the session holding a half-applied transaction.
    The session is closed in every case.
    """
    uow = UnitOfWork(session)
    try:
        yield uow
        uow.commit()
    except BaseException:
        try:
            uow.rollback()
        except Exception:  # keep the original error, still close below
            logger.exception("Unit of work rollback failed")
        raise
    finally:
        uow.close()
