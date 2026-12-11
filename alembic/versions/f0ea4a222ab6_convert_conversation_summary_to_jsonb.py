"""convert conversation summary to jsonb

Revision ID: f0ea4a222ab6
Revises: 5300d6336188
Create Date: 2026-12-05 10:32:21.598452

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = 'f0ea4a222ab6'
down_revision: Union[str, Sequence[str], None] = '5300d6336188'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Clear any old plain-text test summaries so PostgreSQL JSONB cast never fails
    op.execute(
        "UPDATE conversations SET summary = NULL "
        "WHERE summary IS NOT NULL AND summary NOT LIKE '{%';"
    )
    op.alter_column(
        "conversations",
        "summary",
        existing_type=sa.TEXT(),
        type_=postgresql.JSONB(astext_type=sa.Text()),
        existing_nullable=True,
        postgresql_using="summary::jsonb",
    )


def downgrade() -> None:
    op.alter_column(
        "conversations",
        "summary",
        existing_type=postgresql.JSONB(astext_type=sa.Text()),
        type_=sa.TEXT(),
        existing_nullable=True,
        postgresql_using="summary::text",
    )
