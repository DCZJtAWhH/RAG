"""Add evaluation datasets, runs and results."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "evaluation_datasets",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
    )
    op.create_table(
        "evaluation_versions",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("dataset_id", sa.BigInteger(), sa.ForeignKey("evaluation_datasets.id"), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("dataset_id", "number"),
    )
    op.create_table(
        "evaluation_cases",
        sa.Column("version_id", sa.BigInteger(), sa.ForeignKey("evaluation_versions.id"), primary_key=True),
        sa.Column("case_id", sa.Text(), primary_key=True),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("category", sa.Text()),
        sa.Column("tags", JSONB(), nullable=False),
        sa.Column("expected_knowledge_ids", JSONB(), nullable=False),
        sa.UniqueConstraint("version_id", "position"),
    )

    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("version_id", sa.BigInteger(), sa.ForeignKey("evaluation_versions.id"), nullable=False),
        sa.Column("status", sa.Text(), server_default="pending", nullable=False),
        sa.Column("schemes", JSONB(), nullable=False),
        sa.Column("configuration", JSONB(), nullable=False),
        sa.Column("error", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_evaluation_runs_status_id", "evaluation_runs", ["status", "id"])
    op.create_table(
        "evaluation_results",
        sa.Column("run_id", sa.BigInteger(), sa.ForeignKey("evaluation_runs.id"), primary_key=True),
        sa.Column("case_id", sa.Text(), primary_key=True),
        sa.Column("scheme", sa.Text(), primary_key=True),
        sa.Column("status", sa.Text(), server_default="pending", nullable=False),
        sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("claim_token", sa.Uuid()),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("next_retry_at", sa.DateTime(timezone=True)),
        sa.Column("payload", JSONB()),
        sa.Column("error_stage", sa.Text()),
        sa.Column("error_summary", sa.Text()),
    )


def downgrade():
    op.drop_table("evaluation_results")
    op.drop_table("evaluation_runs")
    op.drop_table("evaluation_cases")
    op.drop_table("evaluation_versions")
    op.drop_table("evaluation_datasets")
