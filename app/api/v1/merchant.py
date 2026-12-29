from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.api.deps.merchant import member
from app.api.deps.private_response import PrivateAPIRoute
from app.api.v1.storefronts import router as stores_router
from app.models.database.merchant import Favorite, Membership
from app.models.schemas.merchant import (
    Adjustment,
    Draft,
    History,
    OrderAction,
    ProductEdit,
    Publish,
)
from app.models.schemas.merchant import Query as Browse
from app.services.merchant import Merchant
from app.services.merchant_advisor import Inquiry, advise

router = APIRouter(prefix="/merchant", tags=["merchant"], route_class=PrivateAPIRoute)

Context = Annotated[Merchant, Depends(member)]


@router.get("/me")
async def me(ctx: Context):
    caps = await ctx.call("capabilities")
    if (caps.get("store"), caps.get("source"), caps.get("dataset"), caps.get("version")) != (
        ctx.store.id,
        ctx.store.provider_id,
        ctx.store.dataset_id,
        1,
    ):
        raise HTTPException(503, "SOURCE_MISMATCH")
    return {
        "id": ctx.store.id,
        "name": ctx.store.display_name,
        "role": ctx.member.role,
        "source": ctx.store.provider_id,
        "dataset": ctx.store.dataset_id,
        "actor": ctx.member.actor_ref,
        "write": ctx.writable and caps.get("write") is True,
    }


Session = Annotated[AsyncSession, Depends(get_db)]


async def favorites(ctx, db):
    return list(
        await db.scalars(
            select(Favorite.sku)
            .where(
                Favorite.actor_ref == ctx.member.actor_ref,
                Favorite.dataset_id == ctx.store.dataset_id,
            )
            .limit(100)
        )
    )


@router.get("/categories")
async def categories(ctx: Context):
    return await ctx.call("categories")


@router.get("/dashboard")
async def dashboard(ctx: Context, db: Session, days: Annotated[int, Query(ge=1, le=31)] = 7):
    return await ctx.call("dashboard", "POST", params={"days": days}, json=await favorites(ctx, db))


def advisor_model():
    from app.api.v1 import guest

    try:
        return guest.chat_api.get_chat_service().llm_service
    except HTTPException:
        return None


@router.post("/assistant")
async def assistant(body: Inquiry, ctx: Context, db: Session, model=Depends(advisor_model)):
    report = await dashboard(ctx, db, body.days)
    return await advise(report, body, model if body.use_model else None)


@router.get("/overview")
async def overview(ctx: Context, db: Session):
    keys = await favorites(ctx, db)
    return dict(**await ctx.call("overview", "POST", json=keys), favorites=keys)


@router.get("/inventory")
async def browse(ctx: Context, db: Session, params: Annotated[Browse, Query()]):
    result = await ctx.call("inventory", "POST", json=params.model_dump())
    return dict(**result, favorites=await favorites(ctx, db))


async def get_item(ctx, sku):
    if not sku.upper().startswith("SKU-"):
        raise HTTPException(404, "NOT_FOUND")
    result = await ctx.call("inventory", "POST", json={"q": sku})
    if not result["items"]:
        raise HTTPException(404, "NOT_FOUND")
    return result


@router.get("/inventory/{sku}")
async def item(sku: str, ctx: Context):
    return await get_item(ctx, sku)


@router.put("/favorites/{sku}")
@router.delete("/favorites/{sku}")
async def favorite(sku: str, request: Request, ctx: Context, db: Session):
    sku = sku.upper()
    add = request.method == "PUT"
    if add:
        await get_item(ctx, sku)
    await db.scalar(
        select(Membership).where(Membership.actor_ref == ctx.member.actor_ref).with_for_update()
    )
    key = (ctx.member.actor_ref, ctx.store.dataset_id, sku)
    found = await db.get(Favorite, key)
    if add and not found:
        if len(await favorites(ctx, db)) >= 100:
            raise HTTPException(409, "LIMIT")
        db.add(Favorite(actor_ref=key[0], dataset_id=key[1], sku=sku))
    elif found and not add:
        await db.delete(found)
    await db.commit()
    return {"favorite": add}


@router.get("/orders")
async def orders(ctx: Context, params: Annotated[History, Query()]):
    return await ctx.call("orders", "POST", json=params.model_dump(mode="json"))


@router.get("/orders/{order_id}")
async def order(order_id: str, ctx: Context):
    result = await ctx.call("orders", "POST", json={"order_id": order_id})
    if not result["items"]:
        raise HTTPException(404, "NOT_FOUND")
    return result["items"][0]


@router.get("/movements")
async def movements(ctx: Context, params: Annotated[History, Query()]):
    return await ctx.call("movements", "POST", json=params.model_dump(mode="json"))


Key = Annotated[str, Header(alias="Idempotency-Key", pattern=r"^[a-zA-Z0-9_-]{12,100}$")]


async def submit(ctx, key, body, sku=""):
    if not ctx.writable:
        raise HTTPException(403, "READ_ONLY")
    return await ctx.call(
        "commands",
        "POST",
        json=body.model_dump(),
        params={"sku": sku},
        headers={"Idempotency-Key": key},
    )


@router.post("/orders/{order_id}/actions")
async def handle_order(order_id: str, body: OrderAction, ctx: Context, key: Key):
    return await submit(ctx, key, body, order_id)


@router.post("/products")
async def create(body: Draft, ctx: Context, key: Key):
    return await submit(ctx, key, body)


@router.put("/products/{sku}")
async def edit(sku: str, body: ProductEdit, ctx: Context, key: Key):
    return await submit(ctx, key, body, sku)


@router.post("/inventory/{sku}/listing")
async def listing(sku: str, body: Publish, ctx: Context, key: Key):
    return await submit(ctx, key, body, sku)


@router.post("/inventory/{sku}/adjustments")
async def adjust(sku: str, body: Adjustment, ctx: Context, key: Key):
    return await submit(ctx, key, body, sku)


@router.get("/adjustment-receipt")
async def lookup(ctx: Context, key: Key):
    return await ctx.call("receipt", headers={"Idempotency-Key": key})


# The temporary store exposes only operator routes. Administration stays private.
workspace_router = router
router = APIRouter()
router.include_router(workspace_router)
router.include_router(stores_router, prefix="/merchant", tags=["merchant"])
