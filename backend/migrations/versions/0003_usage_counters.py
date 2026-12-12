"""usage_counters: per-tenant request budgets in fixed windows (ADR-043)

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-13
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "usage_counters",
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("bucket", sa.Text(), nullable=False),
        sa.Column("window_seconds", sa.Integer(), nullable=False),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("count", sa.Integer(), server_default="0", nullable=False),
        sa.PrimaryKeyConstraint("tenant_id", "bucket", "window_seconds", "window_start",
                                name="usage_counters_pkey"),
    )
    op.create_index("usage_counters_window_start_idx", "usage_counters", ["window_start"])


def downgrade() -> None:
    op.drop_index("usage_counters_window_start_idx", table_name="usage_counters")
    op.drop_table("usage_counters")
