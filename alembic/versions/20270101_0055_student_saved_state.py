"""saved Ask AI Tutor chats and the student's own uploaded PDF (new table only)

Revision ID: 20270101_0055
Revises: 20261124_0054
Create Date: 2027-01-01
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "20270101_0055"
down_revision = "20261124_0054"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "student_saved_state",
        sa.Column("user_id", sa.BigInteger(), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True, autoincrement=False),
        sa.Column("kind", sa.String(length=40), primary_key=True),
        sa.Column("data", JSONB(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("student_saved_state")
