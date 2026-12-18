"""Index the supported ledger-range queries.

Revision ID: 016
Revises: 015
Create Date: 2026-12-17

Closes #1140.

The repository layer exposes two ledger-range reads:

* ``LedgerRepository.get_by_range(start, end)`` -- ``ledgers.sequence``
  between two inclusive bounds, ordered by sequence. ``sequence`` is the
  primary key, so the range is already an index scan and needs nothing new.
* ``TransactionRepository.get_by_ledger_range(start, end)`` -- filters
  ``transactions.ledger_sequence`` to an inclusive range and orders by
  ``created_at``. The single-column ``ix_transactions_ledger_sequence``
  finds the rows but leaves the sort to the database; the composite index
  added here carries both columns so the range and the ordering are served
  by one index.

``ProcessedLedgerRepository.get_by_status(status)`` filters by status and
orders by ledger sequence, which the same shape of composite index serves;
it is applied when the deployment already has ``processed_ledgers`` (the ORM
model predates a migration creating that table).

Both indexes lead with the column the range predicate uses, so they also
serve equality lookups on that column (``count_by_ledger``, ``is_processed``).
The narrower single-column indexes are replaced rather than duplicated: the
planner preferred them and kept sorting, which is the cost this revision
removes.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "016"
down_revision: Union[str, None] = "015"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TRANSACTIONS_INDEX = "ix_transactions_ledger_sequence_created_at"
_TRANSACTIONS_OLD_INDEX = "ix_transactions_ledger_sequence"
_PROCESSED_LEDGERS_INDEX = "ix_processed_ledgers_status_ledger_sequence"
_PROCESSED_LEDGERS_OLD_INDEX = "ix_processed_ledgers_status"


def _index_names(table: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    if table not in inspector.get_table_names():
        return set()
    return {index["name"] for index in inspector.get_indexes(table)}


def upgrade() -> None:
    # The composite index leads with ledger_sequence, so it serves every
    # predicate the single-column index did; keeping both only gives the
    # planner a narrower index to prefer, which is what left the ordering
    # to a sort in the first place.
    op.drop_index(_TRANSACTIONS_OLD_INDEX, table_name="transactions")
    op.create_index(
        _TRANSACTIONS_INDEX,
        "transactions",
        ["ledger_sequence", "created_at"],
    )

    # processed_ledgers has an ORM model but no migration creating it yet;
    # index it when the deployment's database already has the table.
    if _PROCESSED_LEDGERS_OLD_INDEX in _index_names("processed_ledgers"):
        op.drop_index(_PROCESSED_LEDGERS_OLD_INDEX, table_name="processed_ledgers")
    if "processed_ledgers" in sa.inspect(op.get_bind()).get_table_names():
        op.create_index(
            _PROCESSED_LEDGERS_INDEX,
            "processed_ledgers",
            ["status", "ledger_sequence"],
        )


def downgrade() -> None:
    if _PROCESSED_LEDGERS_INDEX in _index_names("processed_ledgers"):
        op.drop_index(_PROCESSED_LEDGERS_INDEX, table_name="processed_ledgers")
    if "processed_ledgers" in sa.inspect(op.get_bind()).get_table_names():
        op.create_index(_PROCESSED_LEDGERS_OLD_INDEX, "processed_ledgers", ["status"])

    op.drop_index(_TRANSACTIONS_INDEX, table_name="transactions")
    op.create_index(_TRANSACTIONS_OLD_INDEX, "transactions", ["ledger_sequence"])
