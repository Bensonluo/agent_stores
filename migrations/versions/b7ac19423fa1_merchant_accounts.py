"""Explicit membership for the first merchant dataset."""

import sqlalchemy as sa
from alembic import op

revision = "b7ac19423fa1"
down_revision = "a3f7c9d2e5b1"
branch_labels = None
depends_on = None


def timestamps():
    return [
        sa.Column(name, sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())
        for name in ("created_at", "updated_at")
    ]


def upgrade():
    op.create_table(
        "merchant_stores",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("display_name", sa.String(96), nullable=False),
        sa.Column("dataset_id", sa.String(36), unique=True, nullable=False),
        sa.Column("provider_id", sa.String(32), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.CheckConstraint("id='demo-store' AND provider_id='generated'"),
        *timestamps(),
    )
    op.create_table(
        "merchant_memberships",
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id"), primary_key=True),
        sa.Column("store_id", sa.String(64), sa.ForeignKey("merchant_stores.id"), primary_key=True),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("actor_ref", sa.String(36), unique=True, nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.CheckConstraint("role IN ('viewer','operator')"),
        *timestamps(),
    )
    op.create_table(
        "merchant_membership_events",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("actor_ref", sa.String(36), nullable=False),
        sa.Column("granted_by", sa.String(96), nullable=False),
        sa.Column("action", sa.String(16), nullable=False),
        *timestamps(),
    )
    op.create_table(
        "merchant_favorites",
        sa.Column(
            "actor_ref",
            sa.String(36),
            sa.ForeignKey("merchant_memberships.actor_ref"),
            primary_key=True,
        ),
        sa.Column(
            "dataset_id",
            sa.String(36),
            sa.ForeignKey("merchant_stores.dataset_id"),
            primary_key=True,
        ),
        sa.Column("sku", sa.String(64), primary_key=True),
    )


def downgrade():
    for name in (
        "merchant_favorites",
        "merchant_membership_events",
        "merchant_memberships",
        "merchant_stores",
    ):
        op.drop_table(name)
