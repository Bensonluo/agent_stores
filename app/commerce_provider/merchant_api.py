"""Store-scoped operations, inaccessible to consumer credentials."""

from __future__ import annotations

import hmac
from urllib.parse import unquote
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from app.commerce_provider.core import CommerceProviderCore, request_hash
from app.commerce_provider.dashboard import dashboard, order_tasks
from app.commerce_provider.merchant_commands import execute, receipt
from app.commerce_provider.merchant_queries import browse, focus, history, snapshot
from app.models.schemas.merchant import Command, Draft, History, OrderAction, Query
from app.models.schemas.storefront import StoreId, dataset_for

router = APIRouter(prefix="/internal/merchant/v1")


def revision(core: CommerceProviderCore) -> str:
    c = core.catalog
    # Minted categories append without changing the original addresses.
    return request_hash(
        {
            "taxonomy": c.taxonomy_version,
            "base": [
                x.model_dump(mode="json")
                for x in c.registry_taxonomy().categories[: c._initial_category_count]
            ],
        }
    )


async def bind(core: CommerceProviderCore) -> str:
    def write(db):
        db.execute(
            "INSERT OR IGNORE INTO merchant_binding VALUES(1,'demo-store',?,?)",
            (str(uuid4()), revision(core)),
        )
        row = db.execute("SELECT * FROM merchant_binding").fetchone()
        if row["catalog_revision"] != revision(core):
            raise ValueError("Catalog changed")
        return row["dataset_id"]

    return await core.database.write(write)


async def authorize(request: Request, x_store: StoreId = Header()) -> CommerceProviderCore:
    cfg = request.app.state.commerce_settings
    token = cfg.merchant_token
    if (
        not token
        or token == cfg.auth_token
        or not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), ("Bearer " + token).encode()
        )
    ):
        raise HTTPException(403, "MERCHANT_DENIED")
    core = request.app.state.commerce_core
    if not hasattr(request.app.state, "merchant_revision"):
        request.app.state.merchant_revision = revision(core)
    binding = await core.database.read(
        lambda db: db.execute("SELECT * FROM merchant_binding").fetchone()
    )
    if (
        not binding
        or dataset_for(binding["dataset_id"], x_store) != request.headers.get("x-dataset")
        or binding["catalog_revision"] != request.app.state.merchant_revision
    ):
        raise HTTPException(503, "SOURCE_MISMATCH")
    return core


@router.get("/capabilities")
async def capabilities(request: Request, _core: CommerceProviderCore = Depends(authorize)):
    return {
        "store": request.headers["x-store"],
        "source": "generated",
        "dataset": request.headers["x-dataset"],
        "version": 1,
        "write": request.app.state.commerce_settings.merchant_write_enabled,
    }


@router.post("/inventory")
async def inventory_page(
    request: Request, body: Query, core: CommerceProviderCore = Depends(authorize)
):
    store = request.headers["x-store"]
    return await snapshot(core, lambda db: browse(db, core, body, store), store)


@router.get("/categories")
async def categories(core: CommerceProviderCore = Depends(authorize)):
    return {
        "items": [
            {
                "id": c.category_id,
                "name": c.name,
                "variant": c.variant_key,
                "values": c.variant_values,
                "attrs": [{"name": a.name, "values": a.allowed_values} for a in c.attributes],
            }
            for c in core.catalog.registry_taxonomy().categories
        ][:1024]
    }


@router.post("/dashboard")
async def metrics(
    request: Request, days: int, body: list[str], core: CommerceProviderCore = Depends(authorize)
):
    if len(body) > 100 or not 1 <= days <= 31:
        raise HTTPException(422, "LIMIT")
    store = request.headers["x-store"]
    return await snapshot(core, lambda db: dashboard(db, core, store, days, body), store)


@router.post("/overview")
async def overview(
    request: Request, body: list[str], core: CommerceProviderCore = Depends(authorize)
):
    if len(body) > 100:
        raise HTTPException(422, "LIMIT")
    store = request.headers["x-store"]
    return await snapshot(
        core, lambda db: {**focus(db, core, body, store), **order_tasks(db, core, store)}, store
    )


@router.post("/orders")
async def orders(request: Request, body: History, core: CommerceProviderCore = Depends(authorize)):
    store = request.headers["x-store"]
    return await snapshot(core, lambda db: history(db, core, body, True, store), store)


@router.post("/movements")
async def movements(
    request: Request, body: History, core: CommerceProviderCore = Depends(authorize)
):
    store = request.headers["x-store"]
    return await snapshot(core, lambda db: history(db, core, body, False, store), store)


@router.post("/commands")
async def command(
    body: Command,
    request: Request,
    core: CommerceProviderCore = Depends(authorize),
    x_actor: str = Header(),
    idempotency_key: str = Header(min_length=12, max_length=100),
    sku: str = "",
):
    if not request.app.state.commerce_settings.merchant_write_enabled:
        raise HTTPException(403, "DISABLED")
    if isinstance(body, Draft) == bool(sku):
        raise HTTPException(422, "INVALID")
    result = await execute(
        core,
        x_actor,
        idempotency_key,
        sku if isinstance(body, OrderAction) else sku.upper(),
        body,
        request.headers["x-store"],
        unquote(request.headers["x-store-label"]),
    )
    if "error" in result:
        raise HTTPException(409, result["error"])
    return result


@router.get("/receipt")
async def lookup(
    request: Request,
    core: CommerceProviderCore = Depends(authorize),
    x_actor: str = Header(),
    idempotency_key: str = Header(),
):
    result = await core.database.read(
        lambda db: receipt(db, x_actor, idempotency_key, store=request.headers["x-store"])
    )
    if not result:
        raise HTTPException(404, "UNKNOWN")
    return result
