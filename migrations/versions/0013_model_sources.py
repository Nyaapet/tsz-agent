"""Retire unsupported model selections and cached probe batches."""

from alembic import op

revision = "0013_model_sources"
down_revision = "0012_example_review_v2"


def upgrade() -> None:
    # Probe receipts bind to the whole catalog. Never reuse a partial batch.
    # Existing runs and their ledger retain the model pinned at creation.
    op.execute("""
        UPDATE agent_model_setting
        SET selection = CASE WHEN selection->>'source' = 'opencode'
                THEN '{"source":"direct","provider_id":"deepseek","model_id":"deepseek-flash"}'::jsonb
                ELSE selection END,
            probe_report = NULL
        WHERE selection->>'source' = 'opencode'
           OR probe_report @> '{"report":{"models":[{"source":"opencode"}]}}'::jsonb
    """)


def downgrade() -> None:
    # A rollback cannot restore discarded settings or stale verification receipts.
    pass
