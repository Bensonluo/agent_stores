"""Explicit assignments. A platform admin has no implicit store access."""

from sqlalchemy import CheckConstraint, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.models.database.base import Base, TimestampMixin


class MerchantStore(Base, TimestampMixin):
    __tablename__ = "merchant_stores"
    __table_args__ = (CheckConstraint("provider_id='generated'", name="ck_merchant_source"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(96))
    dataset_id: Mapped[str] = mapped_column(String(36), unique=True)
    provider_id: Mapped[str] = mapped_column(String(32), default="generated")
    active: Mapped[bool] = mapped_column(default=True)


class Membership(Base, TimestampMixin):
    __tablename__ = "merchant_memberships"
    __table_args__ = (CheckConstraint("role IN ('viewer','operator')"),)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    store_id: Mapped[str] = mapped_column(ForeignKey("merchant_stores.id"), primary_key=True)
    role: Mapped[str] = mapped_column(String(16))
    actor_ref: Mapped[str] = mapped_column(String(36), unique=True)
    active: Mapped[bool] = mapped_column(default=True)


class MembershipEvent(Base, TimestampMixin):
    __tablename__ = "merchant_membership_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    actor_ref: Mapped[str] = mapped_column(String(36))
    granted_by: Mapped[str] = mapped_column(String(96))
    action: Mapped[str] = mapped_column(String(16))


class Favorite(Base):
    __tablename__ = "merchant_favorites"
    actor_ref: Mapped[str] = mapped_column(
        ForeignKey("merchant_memberships.actor_ref"), primary_key=True
    )
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("merchant_stores.dataset_id"), primary_key=True
    )
    sku: Mapped[str] = mapped_column(String(64), primary_key=True)
