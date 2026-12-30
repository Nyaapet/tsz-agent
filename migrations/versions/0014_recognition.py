"""Pin each recognition suggestion and blind check to one billable attempt."""

import sqlalchemy as sa
from alembic import op

revision = "0014_recognition"
down_revision = "0013_model_sources"


def upgrade() -> None:
    op.execute("""
        CREATE TABLE agent_recognition_calls (
            request_id uuid NOT NULL,
            phase text NOT NULL,
            fingerprint text NOT NULL,
            call_id uuid NOT NULL UNIQUE,
            result jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (request_id,phase)
        )
    """)


def downgrade() -> None:
    connection = op.get_bind()
    if connection.get_isolation_level() != "READ COMMITTED":
        raise RuntimeError("recognition downgrade requires READ COMMITTED")
    connection.execute(sa.text("LOCK TABLE agent_recognition_calls IN ACCESS EXCLUSIVE MODE"))
    if connection.scalar(sa.text("SELECT EXISTS (SELECT 1 FROM agent_recognition_calls)")):
        raise RuntimeError("cannot downgrade with retained recognition billing evidence")
    op.execute("DROP TABLE agent_recognition_calls")
