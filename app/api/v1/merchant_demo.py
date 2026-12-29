"""A separate ASGI app so demo dependencies can never grant access on regular routes."""

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response

from app.api.deps import get_db
from app.api.deps.merchant import member
from app.api.deps.private_response import PrivateAPIRoute
from app.api.v1 import guest, merchant
from app.config.settings import settings
from app.services.chat.chat_service import ChatService
from app.services.commerce.conversation import CommerceConversation
from app.services.commerce.coverage import SqlCommerceCoverageRecorder
from app.services.commerce.taxonomy import CommerceTaxonomyRegistry
from app.services.merchant_demo import DemoRooms, Room

COOKIE = "agent_store_demo"


def configured_model():
    try:
        return guest.chat_api.get_chat_service().llm_service
    except HTTPException:
        return None


def mount_demo(parent: FastAPI, prefix: str, *, rooms=None, model=configured_model):
    rooms = rooms or DemoRooms()
    parent.state.demo_rooms = rooms
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    app.state.guest_cookie = COOKIE
    cookie_path = prefix + "/demo"
    session = APIRouter(route_class=PrivateAPIRoute)

    def credential(request: Request):
        guest.validate_guest_browser_request(request)
        return request.cookies.get(COOKIE, "")

    async def lease(request: Request):
        room = rooms.lookup(credential(request))
        if room is None:
            raise HTTPException(401, "DEMO_EXPIRED")
        room.active += 1
        try:
            yield room
        finally:
            room.active -= 1
            if room.ended and room.active == 0:
                await room.stack.aclose()

    @session.post("/session")
    async def start(request: Request, response: Response):
        key, room = await rooms.start(credential(request))
        response.set_cookie(
            COOKIE,
            key,
            httponly=True,
            secure=settings.GUEST_COOKIE_SECURE,
            samesite="strict",
            path=cookie_path,
        )
        return room.info()

    @session.get("/session")
    async def status(request: Request):
        room = rooms.lookup(credential(request))
        return room.info() if room else None

    @session.get("/offers")
    async def offers(
        request: Request,
        room: Room = Depends(lease),
        sku: str | None = Query(None, pattern=r"^SKU-M[A-F0-9]{20}$"),
    ):
        """Only public listing facts from this room. Never substitute another SKU."""
        if request.headers.get("x-demo-dataset") != room.merchant.store.dataset_id:
            raise HTTPException(409, "DEMO_CHANGED")
        if sku:
            page = await room.merchant.call("inventory", "POST", json={"q": sku})
        else:
            page = await room.merchant.call("overview", "POST", json=[])
        items = [
            {k: row[k] for k in ("sku", "name", "price", "available")}
            for row in page["items"]
            if row["origin"] == "merchant"
            and row["listed"]
            and not row["anomaly"]
            and (not sku or row["sku"] == sku)
        ]
        # Keep the overview's low-stock ordering, with sold-out items last.
        items.sort(key=lambda item: item["available"] == 0)
        return {"items": items[:3]}

    @session.post("/offers/impressions")
    async def shelf_views(
        body: guest.Impressions,
        page=Depends(offers),
        room: Room = Depends(lease),
        principal=Depends(guest.get_guest_principal),
    ):
        if not set(body.sku_ids) <= {i["sku"] for i in page["items"]}:
            raise HTTPException(404, "Listing not found")
        with guest.commerce_errors():
            await room.purchases.port.record_impressions(principal.user.id, body.sku_ids, "shelf")
        return {"recorded": True}

    @session.delete("/session")
    async def end(request: Request, response: Response, room: Room = Depends(lease)):
        if request.headers.get("x-demo-dataset") != room.merchant.store.dataset_id:
            raise HTTPException(409, "DEMO_CHANGED")
        await rooms.end(credential(request))
        response.delete_cookie(
            COOKIE,
            path=cookie_path,
            httponly=True,
            secure=settings.GUEST_COOKIE_SECURE,
            samesite="strict",
        )
        return {"ended": True}

    async def operator(request: Request, room: Room = Depends(lease)):
        if (
            request.headers.get("x-merchant-store") != "demo-store"
            or request.headers.get("x-demo-dataset") != room.merchant.store.dataset_id
        ):
            raise HTTPException(403, "DEMO_ONLY")
        return room.merchant

    async def database(room: Room = Depends(lease)):
        async with room.sessions() as db:
            yield db

    async def identity(room: Room = Depends(lease)):
        return room.identity

    async def coordinator(room: Room = Depends(lease)):
        return room.coordinator

    async def purchases(room: Room = Depends(lease)):
        return room.purchases

    async def chat(room: Room = Depends(lease)):
        # Never share graph thread identifiers, message stores or the answer cache.
        return ChatService(
            graph=None, llm_service=model(), coordinator=room.coordinator, persister=room.persister
        )

    async def commerce(room: Room = Depends(lease), service: ChatService = Depends(chat)):
        from app.services.intent.guest_funnel import get_guest_intent_funnel

        return CommerceConversation(
            room.purchases,
            room.coordinator,
            room.persister,
            provider=service.llm_service,
            intent_funnel=get_guest_intent_funnel(),
            coverage_recorder=SqlCommerceCoverageRecorder(CommerceTaxonomyRegistry(room.sessions)),
        )

    app.include_router(session)
    app.include_router(merchant.workspace_router)
    app.include_router(guest.router)
    app.dependency_overrides.update(
        {
            get_db: database,
            member: operator,
            merchant.advisor_model: model,
            guest.get_guest_identity_service: identity,
            guest.get_session_coordinator: coordinator,
            guest.get_guest_purchase_service: purchases,
            guest.get_guest_chat_service: chat,
            guest.get_guest_commerce_conversation: commerce,
        }
    )
    parent.mount(cookie_path, app)
