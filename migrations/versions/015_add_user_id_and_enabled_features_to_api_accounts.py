"""Add user_id and enabled_features to api_accounts.

Revision ID: 015
Revises: 014
Create Date: 2026-11-21

Adds user_id (nullable BigInteger/Integer, unique) and enabled_features
(nullable JSON/JSONB) columns to the api_accounts table, plus an index on
user_id so look-ups by authenticated user are fast.

Relates to issue #1230 — return useful client errors for invalid account
features.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "015"
down_revision: Union[str, None] = "014"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_ID = sa.BigInteger().with_variant(sa.Integer(), "sqlite")
_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _sqlite() -> bool:
    return op.get_bind().dialect.name == "sqlite"


def upgrade() -> None:
    if _sqlite():
        # SQLite cannot ALTER a table to add a constraint; batch mode rebuilds
        # the table instead so the same chain runs on the ephemeral database
        # tests/test_migrations.py uses.
        with op.batch_alter_table("api_accounts") as batch_op:
            batch_op.add_column(sa.Column("user_id", _ID, nullable=True))
            batch_op.add_column(sa.Column("enabled_features", _JSON, nullable=True))
            batch_op.create_index("ix_api_accounts_user_id", ["user_id"])
            batch_op.create_unique_constraint("uq_api_accounts_user_id", ["user_id"])
        return

    op.add_column("api_accounts", sa.Column("user_id", _ID, nullable=True))
    op.add_column("api_accounts", sa.Column("enabled_features", _JSON, nullable=True))
    op.create_index("ix_api_accounts_user_id", "api_accounts", ["user_id"])
    op.create_unique_constraint("uq_api_accounts_user_id", "api_accounts", ["user_id"])


def downgrade() -> None:
    if _sqlite():
        with op.batch_alter_table("api_accounts") as batch_op:
            batch_op.drop_constraint("uq_api_accounts_user_id", type_="unique")
            batch_op.drop_index("ix_api_accounts_user_id")
            batch_op.drop_column("enabled_features")
            batch_op.drop_column("user_id")
        return

    op.drop_constraint("uq_api_accounts_user_id", "api_accounts", type_="unique")
    op.drop_index("ix_api_accounts_user_id", table_name="api_accounts")
    op.drop_column("api_accounts", "enabled_features")
    op.drop_column("api_accounts", "user_id")
