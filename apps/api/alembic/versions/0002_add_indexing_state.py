"""Add indexing attempts, leases, and completion metadata."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    table = "knowledge_chunks"
    op.add_column(table, sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False))
    op.add_column(table, sa.Column("claim_token", sa.Uuid()))
    op.add_column(table, sa.Column("lease_expires_at", sa.DateTime(timezone=True)))
    op.add_column(table, sa.Column("next_retry_at", sa.DateTime(timezone=True)))
    op.add_column(table, sa.Column("last_error", sa.Text()))
    op.add_column(table, sa.Column("indexed_at", sa.DateTime(timezone=True)))
    op.create_index("ix_knowledge_chunks_due", table, ["status", "next_retry_at", "id"])


def downgrade():
    table = "knowledge_chunks"
    op.drop_index("ix_knowledge_chunks_due", table_name=table)
    for column in ("indexed_at", "last_error", "next_retry_at", "lease_expires_at", "claim_token", "attempt_count"):
        op.drop_column(table, column)
