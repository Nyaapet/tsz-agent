"""Persist full-key example review claims independently of generation runs."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0012_example_review_v2"
down_revision = "0011_shared_lexicon_candidates"


def upgrade() -> None:
    op.create_table(
        "agent_example_review_batches",
        sa.Column("scope_key", sa.Text(), primary_key=True, server_default=""),
        sa.Column("key", sa.String(64), primary_key=True),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("test_run", sa.Text()),
        sa.CheckConstraint("scope_key = coalesce(test_run, '')"),
        sa.Column("attempts", JSONB, nullable=False),
        sa.Column("item_keys", JSONB, nullable=False),
    )
    op.create_table(
        "agent_example_review_items",
        sa.Column("scope_key", sa.Text(), primary_key=True, server_default=""),
        sa.Column("key", sa.String(64), primary_key=True),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("test_run", sa.Text()),
        sa.CheckConstraint("scope_key = coalesce(test_run, '')"),
        sa.Column("state", sa.String(24), nullable=False),
        sa.Column("attempt_id", UUID),
        sa.Column("recovered_from", UUID),
        sa.Column("deadline", sa.DateTime(timezone=True)),
        sa.Column("reason", sa.Text()),
        sa.Column("verdict", sa.String(16)),
        sa.Column("reported_model", sa.String(100)),
        sa.CheckConstraint(
            "state IN ('not_sent','dispatching','unknown','failed_unbilled','failed_observed','succeeded')"
        ),
    )
    op.create_index(
        "ix_agent_example_review_batches_test_run", "agent_example_review_batches", ["test_run"]
    )
    op.create_index(
        "ix_agent_example_review_batches_pending",
        "agent_example_review_batches",
        ["scope_key", "key"],
        postgresql_where=sa.text(
            "attempts @? '$[*] ? (exists(@.settlement) && !(exists(@.receipt)))'::jsonpath"
        ),
    )
    op.create_index(
        "ix_agent_example_review_items_test_run", "agent_example_review_items", ["test_run"]
    )
    op.create_index(
        "ix_agent_supervisor_runs_direct_pending",
        "agent_supervisor_runs",
        ["id"],
        postgresql_where=sa.text("receipts ? '_direct_finalization'"),
    )


def downgrade() -> None:
    connection = op.get_bind()
    if connection.get_isolation_level() != "READ COMMITTED":
        raise RuntimeError("example review downgrade requires READ COMMITTED")
    connection.execute(
        sa.text(
            "LOCK TABLE agent_example_review_batches, agent_example_review_items "
            "IN ACCESS EXCLUSIVE MODE"
        )
    )
    if connection.scalar(
        sa.text(
            "SELECT EXISTS (SELECT 1 FROM agent_example_review_items) OR EXISTS (SELECT 1 FROM agent_example_review_batches)"
        )
    ):
        raise RuntimeError("cannot downgrade with retained example review evidence")
    op.drop_index("ix_agent_supervisor_runs_direct_pending", table_name="agent_supervisor_runs")
    op.drop_table("agent_example_review_items")
    op.drop_table("agent_example_review_batches")
