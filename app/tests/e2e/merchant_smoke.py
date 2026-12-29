"""Local-only, disposable HTTP smoke. Build frontend/out first, supply Playwright via NODE_PATH."""

import argparse
import asyncio
import getpass
import os
import secrets
import socket
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.deps import get_db
from app.api.v1 import auth, merchant
from app.commerce_provider.api import create_app
from app.commerce_provider.merchant_api import bind
from app.commerce_provider.settings import CommerceProviderSettings
from app.config.settings import settings
from app.core.security import hash_password
from app.models.database.base import Base
from app.models.database.user import User
from app.models.schemas.commerce import CartLineSelection, CatalogBlock
from app.services.commerce.external_port import ExternalCommercePort
from app.services.commerce.service import PurchaseService
from app.services.commerce.tools import create_commerce_tools
from app.services.merchant_members import assign


@asynccontextmanager
async def server(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        runner = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        task = asyncio.create_task(runner.serve(sockets=[sock]))
        try:
            for _ in range(200):
                if runner.started:
                    break
                if task.done():
                    await task
                await asyncio.sleep(0.025)
            assert runner.started
            yield "http://127.0.0.1:" + str(sock.getsockname()[1])
        finally:
            runner.should_exit = True
            await task


async def purchase(sessions, url, token):
    port = ExternalCommercePort(url, token=token)
    try:
        service = PurchaseService(sessions, port)
        start = await service.start(41)
        views = []
        registry = create_commerce_tools(service, 41, views, start)
        for seller in ("nova-shop", None):
            args = {"query": "显示器", "page_size": 8}
            if seller:
                args["store_id"] = seller
            result = await registry.execute("commerce:search_products", args, user_id=41)
            assert result.success, result.message
            view = views[-1]
            if seller:
                scoped = next(b for b in view.blocks if isinstance(b, CatalogBlock))
                assert [i.attributes.get("商户") for i in scoped.items] == [seller]
        block = next(b for b in view.blocks if isinstance(b, CatalogBlock))
        items = block.items
        assert any(i.sku_id.startswith("SKU-0") for i in items)
        offers = [i for i in items if i.name == "枫叶灵动显示器"]
        assert {i.attributes["商户"]: i.unit_price_minor for i in offers} == {
            "demo-store": 49900,
            "nova-shop": 46900,
        }
        item = offers[0]
        assert item.available_quantity == 4
        cart = await service.update_cart_lines(
            41,
            start.purchase_id,
            [CartLineSelection(sku_id=offer.sku_id, quantity=1) for offer in offers],
            start.version,
        )
        q = await service.prepare_checkout(41, start.purchase_id, cart.version)
        o = await service.commit_checkout(41, start.purchase_id, expected_version=q.version)
        assert o.stage == "awaiting_payment"
        for view in (q, o):
            assert view.approval and view.approval.total_minor == 96800
            assert {
                line.attributes["商户"]: line.subtotal_minor for line in view.approval.lines
            } == {
                "demo-store": 49900,
                "nova-shop": 46900,
            }
        paid = await service.mock_pay(41, start.purchase_id, expected_version=o.version)
        assert paid.stage == "paid"
        for offer in offers:
            assert (await port.get_product(41, offer.sku_id)).available_quantity == 3
        print("PASS buyer HTTP search, cart, quote, checkout, payment, inventory")
        return start.purchase_id
    finally:
        await port.aclose()


async def buyer_return(sessions, url, token, purchase_id, *, verify=False):
    from types import SimpleNamespace

    import httpx

    from app.api.v1 import guest
    from app.models.database.session import ChatSession
    from app.services.chat.coordination import SessionCoordinator
    from app.services.commerce.conversation import CommerceConversation

    # In-process ASGI fixture only. Never expose the fixture identity on a listener.
    client_app = FastAPI()
    client_app.include_router(guest.router)
    port = ExternalCommercePort(url, token=token)
    try:
        service = PurchaseService(sessions, port)
        conversation = CommerceConversation(service, SessionCoordinator(sessions), None)
        async with sessions() as db:
            buyer = await db.get(User, 41)
            session = ChatSession(user_id=41, session_metadata={"access_mode": "private"})
            db.add(session)
            await db.commit()
        client_app.dependency_overrides[guest.get_guest_principal] = lambda: SimpleNamespace(
            user=buyer
        )
        client_app.dependency_overrides[guest.get_guest_commerce_conversation] = lambda: (
            conversation
        )
        path = f"/guest/commerce/purchases/{purchase_id}"
        params = {"session_id": session.id, "expected_session_key": session.session_key}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=client_app), base_url="http://test"
        ) as client:
            result = await client.get(path, params=params)
            assert result.is_success, result.text
            rows = {s["store_id"]: s for s in result.json()["seller_orders"]}
            assert rows["demo-store"]["after_sale"] == "none"
            own = rows["nova-shop"]
            assert own["tracking"] == "SIM-2026" and own["total_minor"] == 46900
            if verify:
                assert own["after_sale"] == "refunded" and result.json()["ui"]["stage"] == "paid"
                print("PASS independent refund, other store still paid")
                return
            for _ in range(2):
                out = await client.post(
                    path + "/returns",
                    params=params,
                    json={
                        "sub_id": own["sub_id"],
                        "revision": own["revision"],
                        "reason": "quality",
                    },
                )
                assert out.is_success, out.text
            print("PASS buyer ASGI store return and replay")
    finally:
        await port.aclose()


async def main():
    parser = argparse.ArgumentParser(description="Isolated local store with temporary identities")
    parser.add_argument(
        "--preview", action="store_true", help="Interactive private preview for up to two hours"
    )
    parser.add_argument(
        "--live-model",
        action="store_true",
        help="Use the configured paid model for an isolated browser journey",
    )
    parser.add_argument(
        "--demo-live",
        action="store_true",
        help="Run two browser contexts with the configured model in a private demo",
    )
    parser.add_argument(
        "--demo-offline",
        action="store_true",
        help="Exercise the demo UI and local transaction services with scripted model decisions",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Two independent stores and a guest. Add --live-model for model calls.",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="With --pilot, add a third store and revise a setup using default mixed supply.",
    )
    args = parser.parse_args()
    if args.mixed and not args.pilot:
        parser.error("--mixed requires --pilot")
    if args.pilot and (args.demo_offline or args.demo_live or args.preview):
        parser.error("--pilot requires independent stores")
    if args.demo_offline and (args.demo_live or args.live_model or args.preview):
        parser.error("--demo-offline runs without preview or a live model")
    demo = args.demo_live or args.demo_offline
    if args.demo_live:
        args.live_model = True
    if args.live_model and args.preview:
        parser.error("Choose a preview or a live model test")
    tmp = Path(tempfile.mkdtemp(prefix="merchant-smoke-"))
    token = secrets.token_urlsafe()
    settings.SECRET_KEY = secrets.token_urlsafe(48)
    settings.MERCHANT_TOKEN = secrets.token_urlsafe()
    settings.MERCHANT_ENABLED = settings.MERCHANT_WRITE_ENABLED = not demo
    if args.demo_offline or (args.pilot and not args.live_model):
        settings.GUEST_INTENT_EMBEDDING_PROVIDER = "local"
    settings.COMMERCE_PROVIDER_MODE = "external"
    settings.COMMERCE_EXTERNAL_PROVIDER_URL = ""
    settings.COMMERCE_PROVIDER_TOKEN = token
    provider = create_app(
        CommerceProviderSettings(
            database_path=str(tmp / "provider.db"),
            auth_token=token,
            merchant_token=settings.MERCHANT_TOKEN,
            merchant_write_enabled=True,
        )
    )
    if args.live_model or demo or args.pilot:
        from app.tests.e2e import live_shopping
    engine = create_async_engine("sqlite+aiosqlite:///" + str(tmp / "domain.db"))
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    app = FastAPI()
    app.include_router(auth.router, prefix="/api/v1")
    app.include_router(merchant.router, prefix="/api/v1")

    async def database():
        async with sessions() as db:
            yield db

    app.dependency_overrides[get_db] = database
    prefix = os.environ.get("NEXT_PUBLIC_BASE_PATH", "/store")

    password = (
        getpass.getpass("Set a temporary store password (12–64 ASCII characters): ")
        if args.preview
        else secrets.token_urlsafe(24)
    )
    if not password.isascii() or not 12 <= len(password) <= 64:
        raise ValueError("Use a temporary password of 12–64 ASCII characters")
    async with server(provider) as url:
        settings.COMMERCE_PROVIDER_URL = url
        dataset = await bind(provider.state.commerce_core)
        async with sessions() as db:
            db.add_all(
                [
                    User(id=41, email="buyer@example.org", hashed_password="!"),
                    User(
                        id=42,
                        email="store@example.org",
                        hashed_password=hash_password(password),
                        is_admin=True,
                    ),
                ]
            )
            if args.pilot:
                for uid in (43, 44, 45) if args.mixed else (43, 44):
                    db.add(
                        User(
                            id=uid,
                            email=f"shop{uid}@example.org",
                            hashed_password=hash_password(password),
                        )
                    )
            await db.commit()
            await assign(db, 42, dataset, "operator", "smoke")
        if args.live_model or demo or args.pilot:
            llm, port = live_shopping.install(
                app,
                sessions,
                url,
                token,
                offline=args.demo_offline or (args.pilot and not args.live_model),
            )
        if demo or args.pilot:
            from app.api.v1.merchant_demo import mount_demo

            mount_demo(app, "/api/v1", model=lambda: llm)
        app.mount(prefix or "/", StaticFiles(directory="frontend/out", html=True))
        async with server(app) as front:
            if args.pilot:
                from app.tests.e2e.marketplace_pilot import run_pilot

                try:
                    await run_pilot(
                        front + prefix + "/",
                        password,
                        llm,
                        provider.state.commerce_core,
                        live=args.live_model,
                        mixed=args.mixed,
                    )
                finally:
                    await app.state.demo_rooms.close()
                    await port.aclose()
            elif demo:
                try:
                    await live_shopping.run_demo(front + prefix, llm, offline=args.demo_offline)
                    assert not app.state.demo_rooms.rooms
                    assert (
                        await provider.state.commerce_core.database.read(
                            lambda db: db.execute("SELECT count(*) FROM orders").fetchone()[0]
                        )
                        == 0
                    )
                finally:
                    await app.state.demo_rooms.close()
                    await port.aclose()
            elif args.live_model:
                await live_shopping.run(front + prefix, password, llm, port, sessions)
                live_shopping.verify_provider(tmp / "provider.db")
            if args.preview:
                print(f"{front}{prefix}/merchant/  ·  store@example.org  ·  local simulation only")
                await asyncio.sleep(7200)
            for part in (
                ()
                if args.preview or args.live_model or demo or args.pilot
                else ("stock", "orders", "returns")
            ):
                proc = await asyncio.create_subprocess_exec(
                    "node",
                    str(Path(__file__).with_suffix(".cjs")),
                    front + prefix + "/merchant/",
                    part,
                    env={**os.environ, "SMOKE_PASS": password},
                )
                if await proc.wait():
                    raise RuntimeError("Browser checks failed")
                if part == "stock":
                    purchase_id = await purchase(sessions, url, token)
                else:
                    await buyer_return(sessions, url, token, purchase_id, verify=part == "returns")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
