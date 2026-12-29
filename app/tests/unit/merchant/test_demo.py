"""Private store boundary, without calling any external service."""

import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI

from app.api.v1 import guest, merchant
from app.api.v1.merchant_demo import COOKIE, mount_demo
from app.config.settings import settings
from app.services.merchant_demo import DemoRooms


@pytest.fixture
async def demo(monkeypatch):
    monkeypatch.setattr(settings, "MERCHANT_ENABLED", False)
    monkeypatch.setattr(settings, "MERCHANT_WRITE_ENABLED", False)
    app = FastAPI()
    app.include_router(merchant.router)
    rooms = DemoRooms(limit=2)
    mount_demo(app, "", rooms=rooms, model=lambda: None)
    try:
        yield app, rooms
    finally:
        await rooms.close()


@asynccontextmanager
async def browser(app):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="https://store.test/demo/",
        headers={"Origin": "https://store.test", "X-Rag-Guest": "1"},
    ) as c:
        yield c


async def start(c):
    response = await c.post("session")
    assert response.status_code == 200
    assert "no-store" in response.headers["cache-control"]
    assert "HttpOnly" in response.headers["set-cookie"]
    info = response.json()
    c.headers.update({"X-Demo-Dataset": info["dataset"], "X-Merchant-Store": "demo-store"})
    return info


async def test_demo_browsers_see_only_own_data(demo):
    app, rooms = demo
    async with browser(app) as a, browser(app) as b, browser(app) as third:
        a.cookies.set(guest.COOKIE_NAME, "ordinary-visitor")
        left = await start(a)
        assert left == await start(a)
        right = await start(b)
        assert left["dataset"] != right["dataset"]
        assert (await third.post("session")).status_code == 429
        for c in (a, b):
            assert (await c.get("merchant/me")).json()["write"]
            assert (await c.get("merchant/admin/stores")).status_code == 404
            assert (await c.get("https://store.test/merchant/me")).status_code in {401, 403}
        one = (await a.post("guest/bootstrap", json={})).json()
        two = (await b.post("guest/bootstrap", json={})).json()
        assert one["session"]["session_key"] != two["session"]["session_key"]
        assert a.cookies.get(guest.COOKIE_NAME) == "ordinary-visitor"
        assert (
            await b.get("merchant/me", headers={"X-Demo-Dataset": left["dataset"]})
        ).status_code == 403
        assert (
            await b.get("merchant/me", headers={"X-Merchant-Store": "another"})
        ).status_code == 403
        assert (
            await b.delete("session", headers={"X-Demo-Dataset": left["dataset"]})
        ).status_code == 409
        sku = (await a.get("merchant/overview")).json()["items"][0]["sku"]
        assert (await b.get("merchant/inventory/" + sku)).status_code == 404
        assert (await a.put("merchant/favorites/" + sku)).status_code == 200
        assert (await b.get("merchant/overview")).json()["favorites"] == []
        assert (await a.get("merchant/overview")).json()["favorites"] == [sku]
        old = a.cookies.get(COOKIE)
        assert (await a.delete("session")).status_code == 200
        assert a.cookies.get(COOKIE) is None
        assert a.cookies.get(guest.COOKIE_NAME) == "ordinary-visitor"
        assert rooms.lookup(old) is None
        assert (await a.post("guest/bootstrap", json={})).status_code == 401
        assert (await a.get("merchant/me")).status_code == 401
        assert (await b.get("merchant/me")).status_code == 200
        assert (await start(a))["dataset"] != left["dataset"]


async def test_demo_expiry_and_origin(demo):
    app, rooms = demo
    async with browser(app) as c:
        assert (
            await c.post("session", headers={"Origin": "https://elsewhere.test"})
        ).status_code == 403
        assert (await c.post("session", headers={"X-Rag-Guest": "0"})).status_code == 403
        assert not rooms.rooms
        rooms.ttl = 0.15
        await start(c)
        room = rooms.lookup(c.cookies.get(COOKIE))
        root = room.merchant.provider.state.commerce_settings.database_path
        from pathlib import Path

        assert Path(root).exists()
        await asyncio.sleep(0.3)
        assert not rooms.rooms
        assert (await c.get("merchant/overview")).status_code == 401
        assert not Path(root).exists()


async def test_demo_buyer_only_sees_listed_offers_in_current_room(demo):
    app, _ = demo
    async with browser(app) as a, browser(app) as b:
        assert (await a.get("offers")).status_code == 401
        left = await start(a)
        await start(b)
        assert (
            await b.get("offers", headers={"X-Demo-Dataset": left["dataset"]})
        ).status_code == 409
        first = await a.get("offers")
        assert "no-store" in first.headers["cache-control"]
        seed = first.json()["items"][0]
        assert set(seed) == {"sku", "name", "price", "available"}
        assert seed["available"] == 4
        assert (await b.get("offers", params={"sku": seed["sku"]})).json()["items"] == []
        assert (await a.get("offers?sku=bad")).status_code == 422

        for n in range(4):
            draft = (
                await a.post(
                    "merchant/products",
                    json={
                        "name": f"测试显示器{n}",
                        "category": "monitor",
                        "attributes": {"颜色": "白色"},
                        "price": 52700,
                        "initial": n,
                        "cap": 2,
                    },
                    headers={"Idempotency-Key": f"create_demo_product_{n}"},
                )
            ).json()
            sku = draft["sku"]
            assert (await a.get("offers", params={"sku": sku})).json()["items"] == []
            published = await a.post(
                f"merchant/inventory/{sku}/listing",
                json={"listed": True, "revision": 1},
                headers={"Idempotency-Key": f"publish_demo_product_{n}"},
            )
            assert published.json()["listed"]
            assert (await a.get("offers", params={"sku": sku})).json()["items"] == [
                {"sku": sku, "name": f"测试显示器{n}", "price": 52700, "available": n}
            ]
        items = (await a.get("offers")).json()["items"]
        assert len(items) == 3 and all(item["available"] for item in items)
        await a.post(
            f"merchant/inventory/{sku}/listing",
            json={"listed": False, "revision": 2},
            headers={"Idempotency-Key": "unlist_demo_product"},
        )
        assert (await a.get("offers", params={"sku": sku})).json()["items"] == []


async def test_views_are_bound_to_a_visible_offer_or_an_owned_message(demo):
    from datetime import UTC, datetime

    from app.models.database.message import Message
    from app.models.enums.message import MessageRole
    from app.models.schemas.commerce import CatalogBlock, CommerceView

    app, rooms = demo
    async with browser(app) as c:
        await start(c)
        room = rooms.lookup(c.cookies.get(COOKIE))
        bootstrap = (await c.post("guest/bootstrap", json={})).json()
        session = bootstrap["session"]
        params = {"session_id": session["id"], "expected_session_key": session["session_key"]}
        sku = (await c.get("offers")).json()["items"][0]["sku"]
        shelf = {"sku_ids": [sku]}
        assert (
            await c.post("offers/impressions", json={"sku_ids": ["SKU-00000032"]})
        ).status_code == 404
        assert (await c.post("offers/impressions", json=shelf)).is_success
        assert (await c.post("offers/impressions", json=shelf)).is_success
        card = await room.purchases.port.get_product(1, sku)
        view = CommerceView(
            purchase_id="p",
            version=1,
            stage="shopping",
            snapshot_at=datetime.now(UTC),
            blocks=[CatalogBlock(items=[card])],
        )
        async with room.sessions() as db:
            row = Message(
                session_id=session["id"],
                role=MessageRole.ASSISTANT,
                content="sample",
                message_metadata={"commerce_ui": view.model_dump(mode="json")},
            )
            db.add(row)
            await db.commit()
            body = {**shelf, "message_id": row.id}
        endpoint = "guest/commerce/impressions"
        for invalid, status in [
            ({"message_id": row.id + 100}, 404),
            ({"sku_ids": ["SKU-00000032"]}, 404),
            ({"owner_user_id": 1}, 422),
            ({"sku_ids": [sku] * 6}, 422),
        ]:
            assert (
                await c.post(endpoint, json={**body, **invalid}, params=params)
            ).status_code == status
        for _ in range(2):
            assert (await c.post(endpoint, json=body, params=params)).json() == {"recorded": True}
        metrics = (await c.get("merchant/dashboard")).json()["funnel"]
        assert (metrics["views"], metrics["shelf"], metrics["searches"], metrics["visitors"]) == (
            2,
            1,
            1,
            1,
        )
        assert metrics["products"][0]["sku"] == sku
        assert metrics["cart_visitors"] == metrics["buyers"] == 0
