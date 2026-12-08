"""Record completed knowledge imports for safe retries."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "knowledge_imports",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("imported_count", sa.Integer(), nullable=False),
    )


def downgrade():
    op.drop_table("knowledge_imports")
