"""Small platform administration surface. Granting access never grants the admin store data."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_active_user, get_db, require_admin
from app.api.deps.merchant import enabled, memberships
from app.api.deps.private_response import PrivateAPIRoute
from app.config.settings import settings
from app.models.database.merchant import Membership, MerchantStore
from app.models.database.user import User
from app.models.schemas.storefront import (
    DEFAULT_STORE,
    AccessChange,
    StoreCreate,
    StoreId,
    dataset_for,
)
from app.services.merchant_members import assign

router = APIRouter(route_class=PrivateAPIRoute)
DB = Annotated[AsyncSession, Depends(get_db)]
Admin = Annotated[User, Depends(require_admin)]
Offset = Annotated[int, Query(ge=0, le=100000)]


def info(store):
    return {"id": store.id, "name": store.display_name}


@router.get("/stores")
async def my_stores(db: DB, user: Annotated[User, Depends(get_current_active_user)]):
    rows = (await db.execute(memberships(user).limit(101))).all()
    return {
        "admin": user.is_admin,
        "items": [dict(**info(s), role=m.role) for m, s in rows[:100]],
        "more": len(rows) > 100,
    }


@router.get("/admin/stores")
async def all_stores(db: DB, _admin: Admin, offset: Offset = 0):
    enabled()
    rows = (
        await db.scalars(select(MerchantStore).order_by(MerchantStore.id).offset(offset).limit(101))
    ).all()
    return {"items": [info(s) for s in rows[:100]], "more": len(rows) > 100}


def writes():
    enabled()
    if not settings.MERCHANT_WRITE_ENABLED:
        raise HTTPException(403, "READ_ONLY")


@router.post("/admin/stores", status_code=201)
async def onboard(data: StoreCreate, db: DB, admin: Admin):
    writes()
    root = await db.get(MerchantStore, DEFAULT_STORE, with_for_update=True)
    if not root or not root.active:
        raise HTTPException(409, "BIND_DEMO_FIRST")
    if await db.get(MerchantStore, data.store_id):
        raise HTTPException(409, "STORE_EXISTS")
    if await db.scalar(select(func.count()).select_from(MerchantStore)) >= 100:
        raise HTTPException(409, "STORE_LIMIT")
    s = MerchantStore(
        id=data.store_id,
        display_name=data.display_name,
        dataset_id=dataset_for(root.dataset_id, data.store_id),
    )
    db.add(s)
    try:
        await db.flush()
        await assign(
            db,
            data.operator_user_id,
            s.dataset_id,
            "operator",
            str(admin.id),
            store_id=s.id,
            commit=False,
        )
        result = info(s)
        await db.commit()
        return result
    except (IntegrityError, ValueError) as exc:
        await db.rollback()
        raise HTTPException(409, "CHECK_STORE_AND_ACCOUNT") from exc


@router.get("/admin/stores/{store_id}/members")
async def members(store_id: StoreId, db: DB, _admin: Admin, offset: Offset = 0):
    enabled()
    if not await db.get(MerchantStore, store_id):
        raise HTTPException(404, "NOT_FOUND")
    rows = (
        await db.scalars(
            select(Membership)
            .where(Membership.store_id == store_id, Membership.active.is_(True))
            .order_by(Membership.user_id)
            .offset(offset)
            .limit(101)
        )
    ).all()
    return {
        "items": [{"user_id": m.user_id, "role": m.role} for m in rows[:100]],
        "more": len(rows) > 100,
    }


@router.put("/admin/stores/{store_id}/members/{user_id}")
async def set_access(store_id: StoreId, user_id: int, data: AccessChange, db: DB, admin: Admin):
    writes()
    store = await db.get(MerchantStore, store_id, with_for_update=True)
    if not store:
        raise HTTPException(404, "NOT_FOUND")
    current = await db.get(Membership, (user_id, store_id))
    if current and current.active and current.role == "operator" and data.role != "operator":
        other = await db.scalar(
            select(Membership.user_id)
            .where(
                Membership.store_id == store_id,
                Membership.user_id != user_id,
                Membership.role == "operator",
                Membership.active.is_(True),
            )
            .limit(1)
        )
        if not other:
            raise HTTPException(409, "LAST_OPERATOR")
    try:
        await assign(db, user_id, store.dataset_id, data.role, str(admin.id), store_id=store.id)
    except (IntegrityError, ValueError) as exc:
        await db.rollback()
        raise HTTPException(409, "CHECK_ACCOUNT") from exc
    return {"user_id": user_id, "role": data.role}
