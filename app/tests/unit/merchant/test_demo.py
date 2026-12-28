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
