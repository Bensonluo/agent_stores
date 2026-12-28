"""Single-worker demo stores. Never attach a public demo to the shared provider."""

import asyncio
import secrets
import tempfile
from contextlib import AsyncExitStack
from datetime import timedelta
from pathlib import Path

import httpx
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.commerce_provider.api import create_app
from app.commerce_provider.merchant_api import bind
from app.commerce_provider.settings import CommerceProviderSettings
from app.models.database import user_fact, visitor_preference  # noqa: F401
from app.models.database.base import Base
from app.models.database.merchant import Membership, MerchantStore
from app.models.database.user import User
from app.services.chat.coordination import SessionCoordinator
from app.services.chat.persistence import ChatMessagePersister
from app.services.commerce.external_port import ExternalCommercePort
from app.services.commerce.service import PurchaseService
from app.services.guest_identity import GuestIdentityService
from app.services.merchant import Merchant
from app.services.merchant_members import assign

TTL_SECONDS = 3600
MAX_ROOMS = 16
LOCAL = "http://demo.invalid"


class DemoPort(ExternalCommercePort):
    isolated_demo = True


class DemoMerchant(Merchant):
    def __init__(self, member, store, provider):
        super().__init__(member, store)
        self.provider = provider

    @property
    def writable(self):
        return True

    async def call(self, path, method="GET", **kwargs):
        return await self._send(
            path,
            method,
            LOCAL,
            self.provider.state.commerce_settings.merchant_token,
            transport=httpx.ASGITransport(app=self.provider),
            **kwargs,
        )


def discard_files(root: Path):
    # Only the two databases owned by this room and their SQLite sidecars.
    for name in ("domain.db", "provider.db"):
        for suffix in ("", "-wal", "-shm", "-journal"):
            (root / (name + suffix)).unlink(missing_ok=True)
    root.rmdir()


class Room:
    def __init__(self):
        self.stack = AsyncExitStack()
        self.active = 0
        self.ended = False
        self.timer = None

    async def open(self, ttl):
        root = Path(tempfile.mkdtemp(prefix="agent-store-demo-"))
        self.stack.callback(discard_files, root)
        cfg = CommerceProviderSettings(
            database_path=str(root / "provider.db"),
            taxonomy_path="",
            faults_enabled=False,
            auth_token=secrets.token_urlsafe(),
            merchant_token=secrets.token_urlsafe(),
            merchant_write_enabled=True,
            dynamic_category_limit=10,
        )
        provider = create_app(cfg)
        await self.stack.enter_async_context(provider.router.lifespan_context(provider))
        dataset = await bind(provider.state.commerce_core)
        engine = create_async_engine("sqlite+aiosqlite:///" + str(root / "domain.db"))
        self.stack.push_async_callback(engine.dispose)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        self.sessions = async_sessionmaker(engine, expire_on_commit=False)
        async with self.sessions() as db:
            db.add(
                User(
                    id=1,
                    email="operator@example.invalid",
                    hashed_password="!",
                    is_admin=False,
                    is_active=True,
                )
            )
            await db.flush()
            await assign(db, 1, dataset, "operator", "temporary demo")
            self.merchant = DemoMerchant(
                await db.get(Membership, (1, "demo-store")),
                await db.get(MerchantStore, "demo-store"),
                provider,
            )
        # Seed one offer via normal merchant commands. No orders or revenue are fabricated.
        draft = await self.merchant.call(
            "commands",
            "POST",
            json={
                "name": "枫叶灵动显示器",
                "category": "monitor",
                "attributes": {"品牌": "枫叶", "颜色": "白色"},
                "price": 46900,
                "initial": 4,
                "cap": 2,
            },
            headers={"Idempotency-Key": "demo_create_offer"},
        )
        published = await self.merchant.call(
            "commands",
            "POST",
            params={"sku": draft["sku"]},
            json={"listed": True, "revision": draft["revision"]},
            headers={"Idempotency-Key": "demo_publish_offer"},
        )
        if not published.get("listed"):
            raise RuntimeError("Demo offer initialization failed")
        client = await self.stack.enter_async_context(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=provider))
        )
        self.purchases = PurchaseService(
            self.sessions, DemoPort(LOCAL, token=cfg.auth_token, client=client)
        )
        self.coordinator = SessionCoordinator(self.sessions)
        self.persister = ChatMessagePersister(self.sessions)
        self.identity = GuestIdentityService(self.sessions, ttl=timedelta(seconds=ttl))
        issued = await self.identity.bootstrap(None)
        self.expires = issued.principal.expires_at
        self.deadline = asyncio.get_running_loop().time() + ttl
        assert issued.token_to_set
        return issued.token_to_set

    def info(self):
        return {"dataset": self.merchant.store.dataset_id, "expires_at": self.expires.isoformat()}


class DemoRooms:
    """Bound both live rooms and concurrent allocations. Drain streams before teardown."""

    def __init__(self, *, limit=MAX_ROOMS, ttl=TTL_SECONDS):
        self.limit = limit
        self.ttl = ttl
        self.rooms: dict[str, Room] = {}
        self.opening = 0
        self.pending = set()

    def lookup(self, key):
        room = self.rooms.get(key)
        if room is not None and asyncio.get_running_loop().time() < room.deadline:
            return room
        return None

    async def start(self, key):
        room = self.lookup(key)
        if room:
            return key, room
        if len(self.rooms) + self.opening >= self.limit or self.opening >= 2:
            raise HTTPException(429, "DEMO_FULL")
        self.opening += 1
        room = Room()
        try:
            key = await room.open(self.ttl)
            self.rooms[key] = room
            room.timer = asyncio.get_running_loop().call_at(room.deadline, self.expire, key)
            return key, room
        except BaseException:
            await room.stack.aclose()
            raise
        finally:
            self.opening -= 1

    def expire(self, key):
        task = asyncio.create_task(self.end(key))
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)

    async def end(self, key):
        room = self.rooms.pop(key, None)
        if room:
            room.ended = True
            room.timer.cancel()
            if not room.active:
                await room.stack.aclose()

    async def close(self):
        for key in list(self.rooms):
            await self.end(key)
        await asyncio.gather(*self.pending)
