from fastapi import Depends, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_active_user, get_db
from app.config.settings import settings
from app.models.database.merchant import Membership, MerchantStore
from app.models.database.user import User
from app.services.merchant import Merchant


def enabled():
    if not settings.MERCHANT_ENABLED:
        raise HTTPException(503, "SOURCE_DISABLED")


def memberships(user: User):
    enabled()
    if user.is_guest:
        raise HTTPException(403, "MEMBERS_ONLY")
    return (
        select(Membership, MerchantStore)
        .join(MerchantStore, MerchantStore.id == Membership.store_id)
        .where(
            Membership.user_id == user.id,
            Membership.active.is_(True),
            MerchantStore.active.is_(True),
        )
        .order_by(MerchantStore.id)
    )


async def member(
    user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
    x_merchant_store: str | None = Header(None, max_length=64),
) -> Merchant:
    stmt = memberships(user)
    if x_merchant_store is not None:
        stmt = stmt.where(MerchantStore.id == x_merchant_store)
    rows = (await db.execute(stmt.limit(2))).all()
    if not rows:
        raise HTTPException(403, "MEMBERS_ONLY")
    if len(rows) > 1:
        raise HTTPException(409, "SELECT_STORE")
    return Merchant(*rows[0])
