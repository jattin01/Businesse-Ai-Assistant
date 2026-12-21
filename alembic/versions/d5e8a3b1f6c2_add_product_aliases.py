"""add product_aliases (products a shop picked for its own words)

Revision ID: d5e8a3b1f6c2
Revises: c1a8f4e2b9d3
Create Date: 2026-12-21 00:00:00.000000
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "d5e8a3b1f6c2"
down_revision: Union[str, Sequence[str], None] = "c1a8f4e2b9d3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "product_aliases",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("said", sa.String(200), nullable=False),
        sa.Column("inventory_id", sa.Integer(), sa.ForeignKey("inventory.id", ondelete="CASCADE"), nullable=False),
        sa.Column("hits", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id", "said", "inventory_id", name="uq_product_alias"),
    )
    op.create_index("ix_product_aliases_id", "product_aliases", ["id"])
    op.create_index("ix_product_aliases_user_said", "product_aliases", ["user_id", "said"])


def downgrade() -> None:
    op.drop_index("ix_product_aliases_user_said", "product_aliases")
    op.drop_index("ix_product_aliases_id", "product_aliases")
    op.drop_table("product_aliases")
