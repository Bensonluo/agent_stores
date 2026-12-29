"""Browser journeys with either scripted or opt-in live models and disposable stores."""

import asyncio
import json
import logging
import os
import sqlite3
from collections import Counter
from contextlib import closing
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter

from sqlalchemy import select

from app.api.v1 import guest
from app.config.settings import settings
from app.models.database import user_fact, visitor_preference  # noqa: F401
from app.models.database.message import Message
from app.services.chat.chat_service import ChatService
from app.services.chat.coordination import SessionCoordinator
from app.services.chat.persistence import ChatMessagePersister
from app.services.commerce.conversation import CommerceConversation
from app.services.commerce.coverage import SqlCommerceCoverageRecorder
from app.services.commerce.external_port import ExternalCommercePort
from app.services.commerce.service import PurchaseService
from app.services.commerce.taxonomy import CommerceTaxonomyRegistry
from app.services.guest_identity import GuestIdentityService
from app.services.intent.guest_funnel import get_guest_intent_funnel
from app.services.llm.factory import LLMFactory

_ROUTING = ContextVar("measured_shopping_router", default=False)


class Measured:
    """Count actual responses. Never synthesize a plan or change a tool call."""

    def __init__(self):
        self.inner = LLMFactory.create_from_settings()
        self.calls = 0
        self.usages = []
        self.tools = Counter()
        self.timings = []
        self.turn = 0
        self._seen_turn = None
        self._seen_tools = set()

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _repetitions(self, calls):
        """Compare requests in memory only. Emit no arguments, keys, or digests."""
        if self._seen_turn != self.turn:
            self._seen_tools.clear()
            self._seen_turn = self.turn
        duplicates = []
        unparsed = 0
        for call in calls:
            args = call.get("arguments")
            try:
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    unparsed += 1
                    continue
                key = (call["name"], json.dumps(args, sort_keys=True, allow_nan=False))
            except (TypeError, ValueError, RecursionError):
                unparsed += 1
                continue
            if key in self._seen_tools:
                duplicates.append(call["name"])
            self._seen_tools.add(key)
        return duplicates, unparsed

    async def call(self, method, *args, **kwargs):
        self.calls += 1
        if self.calls > 30:
            raise RuntimeError("Live smoke call limit")
        tools = kwargs.get("tools") or (
            args[1] if len(args) > 1 and method == "generate_with_tools" else []
        )
        event = {
            "turn": self.turn,
            "phase": "route" if method == "generate" else "plan",
            # Preserve the historical phase field for compare_shopping_speed.
            # A plain generation outside route() can also be a fit/cart check.
            "auxiliary": method == "generate" and not _ROUTING.get(),
            "tool_count": len(tools),
            "schema_chars": len(json.dumps(tools, ensure_ascii=False, default=str)) if tools else 0,
        }
        self.timings.append(event)
        start = perf_counter()
        try:
            result = await getattr(self.inner, method)(*args, **kwargs)
        except BaseException as exc:
            event["error"] = type(exc).__name__
            raise
        finally:
            event["ms"] = round((perf_counter() - start) * 1000, 2)
        self.usages.append(result.usage or {})
        names = [item["name"] for item in (result.tool_calls or [])]
        duplicates, unparsed = self._repetitions(result.tool_calls or [])
        finish = getattr(result, "finish_reason", None)
        if method == "generate_with_tools" and not names:
            event["phase"] = "reply"
        event.update(
            model=result.model,
            tools=names,
            repeated_tools=duplicates,
            unparsed_tools=unparsed,
            truncated=finish in {"length", "max_tokens", "max_output_tokens"} if finish else None,
            **{
                k: (result.usage or {}).get(k)
                for k in ("prompt_tokens", "completion_tokens", "cached_tokens")
            },
        )
        self.tools.update(names)
        print(
            "LLM",
            self.calls,
            result.model,
            method,
            names,
            result.usage and result.usage.get("total_tokens"),
            flush=True,
        )
        return result

    async def generate(self, *args, **kwargs):
        return await self.call("generate", *args, **kwargs)

    async def generate_with_tools(self, *args, **kwargs):
        return await self.call("generate_with_tools", *args, **kwargs)


class MeasuredCommerce(CommerceConversation):
    async def route(self, *args, **kwargs):
        prior_calls = self.provider.calls if isinstance(self.provider, Measured) else 0
        start = perf_counter()
        token = _ROUTING.set(True)
        try:
            response = await super().route(*args, **kwargs)
        finally:
            _ROUTING.reset(token)
        if isinstance(self.provider, Measured):
            self.provider.timings.append(
                {
                    "turn": self.provider.turn,
                    "phase": "funnel",
                    "layer": response.layer
                    or (
                        "fallback"
                        if response.fallback
                        else "semantic"
                        if self.provider.calls > prior_calls
                        else "state"
                    ),
                    "ms": round((perf_counter() - start) * 1000, 2),
                }
            )
        return response


def install(app, sessions, url, token, *, offline=False, client=None):
    # The visitor origin and both databases belong to this isolated run.
    settings.RATE_LIMIT_ENABLED = False
    settings.GUEST_COOKIE_SECURE = False
    settings.CORS_ORIGINS = []
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if offline:
        from app.tests.evaluation.test_guest_commerce_flow import ScriptedShoppingLLM

        llm = ScriptedShoppingLLM()
        # The model selects the search and recent-order tools only. Cart, checkout
        # and return actions must come from the actual browser controls.
        llm.plans = [
            {"tool": "search_products", "arguments": {"query": "海盐晴空显示器"}},
            None,
            {"tool": "list_recent_orders", "arguments": {}},
            None,
        ]
    else:
        llm = Measured()
    port = ExternalCommercePort(url, token=token, client=client)
    purchases = PurchaseService(sessions, port)
    coordinator = SessionCoordinator(sessions)
    persister = ChatMessagePersister(sessions)
    service = ChatService(graph=None, llm_service=llm, coordinator=coordinator, persister=persister)
    commerce = MeasuredCommerce(
        purchases,
        coordinator,
        persister,
        provider=llm,
        intent_funnel=get_guest_intent_funnel(allow_remote=not offline),
        coverage_recorder=SqlCommerceCoverageRecorder(CommerceTaxonomyRegistry(sessions)),
    )
    identity = GuestIdentityService(sessions)
    app.include_router(guest.router, prefix="/api/v1")
    app.dependency_overrides[guest.get_guest_identity_service] = lambda: identity
    app.dependency_overrides[guest.get_guest_purchase_service] = lambda: purchases
    app.dependency_overrides[guest.get_session_coordinator] = lambda: coordinator
    app.dependency_overrides[guest.get_guest_chat_service] = lambda: service
    app.dependency_overrides[guest.get_guest_commerce_conversation] = lambda: commerce

    @app.get("/health")
    async def healthy():
        return {"status": "ok"}

    return llm, port


async def run(front, password, llm, port, sessions):
    try:
        env = {
            k: os.environ[k]
            for k in (
                "PATH",
                "HOME",
                "TMPDIR",
                "NODE_PATH",
                "PLAYWRIGHT_BROWSERS_PATH",
                "MERCHANT_SHOTS",
            )
            if k in os.environ
        }
        proc = await asyncio.create_subprocess_exec(
            "node",
            str(Path(__file__).with_suffix(".cjs")),
            front + "/",
            env={**env, "SMOKE_PASS": password},
        )
        try:
            code = await asyncio.wait_for(proc.wait(), timeout=450)
        except TimeoutError:
            proc.terminate()
            await proc.wait()
            raise
        if code:
            raise RuntimeError("Real model journey failed")
        async with sessions() as db:
            messages = await db.scalars(
                select(Message.message_metadata).order_by(Message.id).limit(24)
            )
            steps = [step for meta in messages if meta for step in meta.get("executed_tools", [])]
        required = [
            {"commerce_search_products"},
            {"commerce_compare_products"},
            {"commerce_edit_cart", "commerce_update_cart_lines"},
            {"commerce_prepare_checkout"},
        ]
        for group in required:
            if not group.intersection(llm.tools) or not any(
                s["tool"] in group and s["ok"] and not s.get("server_side") for s in steps
            ):
                raise RuntimeError(f"Missing successful model step: {sorted(group)}")
        print("Recorded steps", [(s["tool"], s["ok"]) for s in steps][:30])
        print("PASS live tool use", llm.calls, dict(llm.tools))
    finally:
        await port.aclose()


def verify_provider(path: Path) -> None:
    """Independently reconcile the disposable provider ledger after browser checks."""
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        assert db.execute("SELECT count(*) FROM orders").fetchone() == (1,)
        assert db.execute("SELECT total_minor, status FROM payments LIMIT 2").fetchall() == [
            (96800, "paid")
        ]
        assert db.execute("""
            SELECT store_id, total_minor, fulfillment, status, restocked FROM seller_orders
            LEFT JOIN seller_state USING(sub_id) LEFT JOIN seller_returns USING(sub_id)
            ORDER BY store_id LIMIT 3
        """).fetchall() == [
            ("demo-store", 49900, None, None, None),
            ("nova-shop", 46900, "completed", "refunded", 1),
        ]
        events = db.execute("""
            SELECT store_id, action FROM seller_events JOIN seller_orders USING(sub_id)
            ORDER BY revision LIMIT 7
        """).fetchall()
        assert events == [
            ("nova-shop", action)
            for action in ("accept", "ship", "complete", "request", "approve", "receive")
        ]
        assert db.execute("SELECT delta FROM stock_deltas LIMIT 3").fetchall() == [(-1,), (-1,)]
        assert db.execute(
            "SELECT store_id FROM return_stock JOIN seller_orders USING(sub_id) LIMIT 2"
        ).fetchall() == [("nova-shop",)]
    print("PASS ledger: one payment, two sellers, one return and restock")


async def run_demo(front, llm, *, offline=False):
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "HOME",
            "TMPDIR",
            "NODE_PATH",
            "PLAYWRIGHT_BROWSERS_PATH",
            "MERCHANT_SHOTS",
        )
        if k in os.environ
    }
    proc = await asyncio.create_subprocess_exec(
        "node",
        str(Path(__file__).with_name("demo_store.cjs")),
        front + "/",
        *(["--buttons"] if offline else []),
        env=env,
    )
    try:
        code = await asyncio.wait_for(proc.wait(), timeout=420)
    except TimeoutError:
        proc.terminate()
        await proc.wait()
        raise
    if offline:
        if code or not llm.tool_messages:
            raise RuntimeError("Offline demo browser check failed")
        print("PASS isolated demo with scripted model")
        return
    if (
        code
        or not llm.tools.get("commerce_search_products")
        or not llm.tools.get("commerce_prepare_checkout")
    ):
        raise RuntimeError("Demo browser or model check failed")
    print("PASS isolated demo", llm.calls, dict(llm.tools))
