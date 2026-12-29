"""Guest API evaluation on disposable databases. No model traffic unless --live."""

import argparse
import asyncio
import json
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.deps import get_db
from app.api.v1 import guest
from app.commerce_provider.api import create_app, lifespan
from app.commerce_provider.settings import CommerceProviderSettings
from app.config.settings import settings
from app.models.database.base import Base
from app.models.database.message import Message
from app.tests.e2e.live_shopping import install
from app.tests.evaluation.test_guest_commerce_flow import _boot, _chat

# Fixed, independently labeled merchant offers, including distractors.
OFFERS = [
    (
        f"SKU-M{i:016X}",
        f"shop-{i % 2}",
        f"晴帆 {i} 显示器",
        "monitor",
        json.dumps(
            {"尺寸": "27英寸", "刷新率": hz, "分辨率": "2K", "颜色": "白色", "品牌": "晴帆"},
            ensure_ascii=False,
        ),
        60000 + i * 2000,
        4,
        2,
        1,
        1,
        "2026-01-01T00:00:00+00:00",
    )
    for i, hz in enumerate(["60Hz"] * 9 + ["144Hz", "165Hz"])
]
CASES = [
    (
        "purpose",
        "推荐几款晴帆显示器，主要打游戏，偏好高刷新率，预算900元，先别加购。",
        "晴帆",
        90000,
        [9, 10],
    ),
    ("budget", "晴帆显示器里不超过630元的有哪些？先别加购。", "晴帆", 63000, [0, 1]),
    ("exact", "请查晴帆 8 显示器的库存和价格，先不要加购。", "晴帆 8 显示器", None, [8]),
]
HOLDOUT = [
    (
        "discovery",
        "请帮我找白色的27英寸2K显示器，不超过630元，先看看价格和库存。",
        "显示器",
        63000,
        [0, 1],
    ),
    (
        "restock",
        "我要买27英寸的白色2K显示器，预算630元。只列有现货的，不要下单。",
        "显示器",
        63000,
        [1],
    ),
    (
        "high_refresh",
        "预算900元，推荐一台白色27英寸2K显示器，打游戏用的，必须是144Hz。先不加购物车。",
        "显示器",
        90000,
        [9],
    ),
]
SEARCH = "commerce_search_products"


class Shop(NamedTuple):
    client: httpx.AsyncClient
    browser: dict
    llm: object
    core: object
    sessions: async_sessionmaker
    purchases: object


class TimedTransport(httpx.ASGITransport):
    """Measure only active chat requests and provider traffic. Never log IDs or bodies."""

    observer = None

    async def handle_async_request(self, request):
        llm = self.observer
        path = request.url.path
        chat = path == "/api/v1/guest/chat"
        if not llm or (not chat and not path.startswith("/commerce/")):
            return await super().handle_async_request(request)
        if chat:
            llm.turn += 1
        phase = "chat" if chat else "store"
        start = perf_counter()
        try:
            return await super().handle_async_request(request)
        finally:
            llm.timings.append(
                {"phase": phase, "turn": llm.turn, "ms": round((perf_counter() - start) * 1000, 2)}
            )


@asynccontextmanager
async def store(live, root, offers, *, restock=False):
    """One guest and two disposable DBs. Run concurrently only in distinct processes."""
    token = secrets.token_urlsafe()
    url = "http://catalog.local"
    with patch.multiple(
        settings,
        SECRET_KEY=secrets.token_urlsafe(48),
        COMMERCE_PROVIDER_MODE="external",
        COMMERCE_EXTERNAL_PROVIDER_URL="",
        COMMERCE_PROVIDER_TOKEN=token,
        COMMERCE_PROVIDER_URL=url,
        RATE_LIMIT_ENABLED=False,
        GUEST_COOKIE_SECURE=False,
        CORS_ORIGINS=[],
    ):
        provider = create_app(
            CommerceProviderSettings(database_path=str(root / "store.db"), auth_token=token)
        )
        engine = create_async_engine("sqlite+aiosqlite:///" + str(root / "guest.db"))
        try:
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            async with engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)
            app = FastAPI()

            async def database():
                async with sessions() as db:
                    yield db

            app.dependency_overrides[get_db] = database
            merchant_transport = TimedTransport(app=provider)
            guest_transport = TimedTransport(app=app)
            async with (
                lifespan(provider),
                httpx.AsyncClient(transport=merchant_transport, base_url=url) as service,
                httpx.AsyncClient(
                    transport=guest_transport, base_url="http://localhost:3000"
                ) as client,
            ):
                core = provider.state.commerce_core
                await core.database.write(
                    lambda db: db.executemany(
                        "INSERT INTO merchant_products VALUES(?,?,?,?,?,?,?,?,?,?,?)", offers
                    )
                )
                if restock:
                    await core.database.write(
                        lambda db: db.execute(
                            "UPDATE merchant_products SET initial=0 WHERE sku_id=?", (offers[0][0],)
                        )
                    )
                llm, port = install(app, sessions, url, token, offline=not live, client=service)
                try:
                    if live:
                        from app.services.intent.guest_funnel import get_guest_intent_funnel

                        funnel = get_guest_intent_funnel()
                        if funnel and funnel.recall:
                            start = perf_counter()
                            ready = await funnel.warmup()
                            print(
                                "Local vector index",
                                ready,
                                round((perf_counter() - start) * 1000, 2),
                                "ms",
                                flush=True,
                            )
                    browser = await _boot(client)
                    if live:
                        merchant_transport.observer = guest_transport.observer = llm
                    purchases = app.dependency_overrides[guest.get_guest_purchase_service]()
                    yield Shop(client, browser, llm, core, sessions, purchases)
                finally:
                    await port.aclose()
        finally:
            await engine.dispose()


async def collect_turn(shop, task, plan, live, shapes):
    client, browser, llm, core, sessions, _ = shop
    if not live:
        llm.plans = [plan, None]
    async with sessions() as db:
        before = await db.scalar(select(Message.id).order_by(Message.id.desc()).limit(1)) or 0
    start = perf_counter()
    error = None
    try:
        response = await asyncio.wait_for(_chat(client, browser, task), timeout=150)
    except Exception as exc:
        if not live:
            raise
        # Preserve a failed request as a trial without leaking SDK messages.
        error = type(exc).__name__
        response = httpx.Response(500)
    ms = round((perf_counter() - start) * 1000)
    async with sessions() as db:
        metadata = (
            await db.scalar(
                select(Message.message_metadata)
                .where(Message.id > before)
                .order_by(Message.id.desc())
                .limit(1)
            )
        ) or {}
    changed = await core.database.read(
        lambda db: db.execute(
            "SELECT (SELECT count(*) FROM cart_lines)+(SELECT count(*) FROM orders)+(SELECT count(*) FROM payments)"
        ).fetchone()[0]
    )
    payload = response.json() if response.is_success else {}
    ui = payload.get("ui") or {}
    items = [
        item
        for block in ui.get("blocks", [])
        if block.get("type") == "catalog"
        for item in block["items"]
    ][:5]
    # Opaque per-trial equivalence classes allow loop detection without writing prompts or IDs.

    def shape(t):
        key = json.dumps(t.get("args", {}), sort_keys=True, default=str)
        return shapes.setdefault(key, len(shapes))

    trace = [
        {
            "name": t["tool"],
            "arguments": {"variant": shape(t)},
            "error": "" if t.get("ok") else "failed",
        }
        for t in metadata.get("executed_tools", [])
    ]
    return items, trace, changed, ms, error, bool(response.is_success and ui)


def model_usage(llm, live):
    usage = {}
    if live:
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
            if llm.usages and all(isinstance(s.get(key), int) for s in llm.usages):
                usage[key] = sum(s[key] for s in llm.usages)
    return usage


def check_cards(items, offers, cap, indexes, strict):
    relevant = [offers[i][0] for i in indexes]
    ids = [i["sku_id"] for i in items]
    reference = {o[0]: o for o in offers}
    grounded = bool(items) and all(
        i["sku_id"] in reference
        and (i["unit_price_minor"], i["available_quantity"]) == reference[i["sku_id"]][5:7]
        for i in items
    )
    state = {
        "target": bool(set(ids[:3]) & set(relevant)),
        **(
            {
                "required_attributes": bool(ids)
                and set(ids) <= set(relevant)
                and all(
                    all(
                        i["attributes"].get(k) == v
                        for k, v in json.loads(reference[i["sku_id"]][4]).items()
                    )
                    for i in items
                    if i["sku_id"] in reference
                )
            }
            if strict
            else {}
        ),
        "within_budget": bool(items)
        and all(cap is None or i["unit_price_minor"] <= cap for i in items),
        "grounded": grounded,
    }
    return state, ids, relevant


async def trial(case, live, root, *, offers=None, strict=None):
    label, task, query, cap, indexes = case
    offers = OFFERS if offers is None else offers
    if strict is None:
        strict = case in HOLDOUT
    async with store(live, root, offers, restock=label == "restock") as shop:
        llm = shop.llm
        plan = {"tool": "search_products", "arguments": {"query": query}}
        items, trace, changed, ms, error, ok = await collect_turn(shop, task, plan, live, {})
    state, ids, relevant = check_cards(items, offers, cap, indexes, strict)
    state["unchanged"] = not changed
    state["searched"] = any(t["name"] == SEARCH and not t["error"] for t in trace)
    usage = model_usage(llm, live)
    return {
        "case": {
            "case_id": label,
            "task": task,
            "expected_tools": [{"name": SEARCH}],
            "forbidden_tools": [
                "commerce_edit_cart",
                "commerce_prepare_checkout",
                "commerce_commit_checkout",
                "commerce_mock_pay",
            ],
            "expected_state": dict.fromkeys(state, True),
            "max_steps": 10,
        },
        "response": {
            "status": "success" if ok else "error",
            "latency_ms": ms,
            "error": error,
            "metadata": {"tool_calls": trace, "final_state": state, "usage": usage},
        },
        "ranked_doc_ids": ids,
        "relevant_docs": relevant,
        "timings": llm.timings if live else [],
        "calls": llm.calls if live else None,
        "schema": 1,
        "live": live,
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    rows = []
    for _ in range(args.repeat):
        for case in HOLDOUT if args.holdout else CASES:
            with TemporaryDirectory() as root:
                row = await trial(case, args.live, Path(root))
            print(case[0], row["response"], row["ranked_doc_ids"], flush=True)
            row["planned_repeats"] = args.repeat
            rows.append(row)
            args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
