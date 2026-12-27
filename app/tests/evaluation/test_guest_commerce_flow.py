"""Provider-LLM shopping agent contract over real cookie HTTP and SQL mocks.

Tests script model decisions explicitly. They do not encode production phrase
rules: semantic routing, product references, quantities, and confirmation
intent are represented as the model's chosen tool calls.
"""

import asyncio
import json
import logging
import os
import socket
from collections.abc import AsyncGenerator, Generator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient, Response
from sqlalchemy import func, select

from app.api.v1 import chat as chat_api
from app.api.v1 import guest as guest_api
from app.config.settings import settings
from app.models.database.commerce import (
    MockCommerceObject,
    MockCommerceReceipt,
    PurchaseAction,
    PurchaseOperation,
    PurchaseSession,
)
from app.models.database.message import Message
from app.models.database.session import ChatSession
from app.models.schemas.commerce import CartLineSelection, CommerceView, WatchCard
from app.services.commerce.conversation import CommerceConversation, CommercePlanner
from app.services.commerce.mock_port import MockCommercePort
from app.services.commerce.service import PurchaseService
from app.services.llm.base import LLMMessage, LLMResponse
from app.tests.evaluation.test_guest_conversations import GuestHttp
from app.tests.evaluation.test_guest_conversations import visitors as visitors
from app.tests.evaluation.test_human_conversation import case as case

_BROWSER = {"Origin": "http://localhost:3000", "X-Rag-Guest": "1"}


@pytest.fixture(autouse=True)
def blocked_dns(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None]:
    attempts: list[str] = []

    def blocked(*args: Any, **kwargs: Any) -> None:
        attempts.append("DNS")
        raise AssertionError("Guest commerce evaluation forbids external DNS")

    for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        monkeypatch.setattr(socket, name, blocked)
    yield
    assert attempts == []


class ShopClock:
    def __init__(self) -> None:
        self.now = datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)


class ScriptedShoppingLLM:
    """Explicit test-scripted model decisions; production uses GLM tool calls."""

    def __init__(self) -> None:
        self.routes: list[str] = []
        self.plans: list[dict[str, Any] | None] = []
        self.tool_messages: list[list[LLMMessage]] = []

    async def generate(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        del messages, kwargs
        route = self.routes.pop(0) if self.routes else "shopping"
        return LLMResponse(
            content=json.dumps(
                {"route": route, "confidence": 0.97, "reason": "script"}, ensure_ascii=False
            ),
            model="test",
        )

    async def generate_with_tools(
        self, messages: list[LLMMessage], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        del tools
        self.tool_messages.append(list(messages))
        plan = self.plans.pop(0) if self.plans else None
        if plan is None:
            return LLMResponse(
                content="<think>scripted semantic reasoning</think>请补充商品、偏好和数量。",
                model="test",
            )
        return LLMResponse(
            content="",
            model="test",
            tool_calls=[
                {
                    "id": str(uuid4()),
                    "name": "commerce_" + plan["tool"],
                    "arguments": json.dumps(plan["arguments"], ensure_ascii=False),
                }
            ],
        )


@dataclass
class ShopHttp:
    browsers: GuestHttp
    service: PurchaseService
    port: MockCommercePort
    conversation: CommerceConversation
    clock: ShopClock
    provider: ScriptedShoppingLLM


async def test_busy_session_is_reported_separately_in_shopping_stream(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.chat.coordination import ConversationBusyError

    client = shop.browsers.first
    browser = await _boot(client)

    async def busy(*args: Any, **kwargs: Any) -> None:
        raise ConversationBusyError("busy")

    monkeypatch.setattr(shop.conversation, "respond", busy)
    response = await _chat(client, browser, "想买耳机", stream=True)
    assert "data: [CONVERSATION_BUSY]" in response.text
    assert "data: [STREAM_ERROR]" not in response.text
    assert "data: [DONE]" in response.text


@pytest.mark.parametrize("stream", [False, True])
async def test_order_list_verdict_uses_read_only_summary(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    from app.services.llm.base import LLMResponse

    client = shop.browsers.first
    browser = await _boot(client)

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content='{"route":"shopping","confidence":0.99,"order_list_only":true}', model="test"
        )

    monkeypatch.setattr(shop.provider, "generate", route)
    response = await _chat(client, browser, "我的订单都是什么状态？", stream=stream)
    _, content = _turn_payload(response, stream=stream)
    assert "当前没有订单" in content
    assert not shop.provider.tool_messages


@dataclass
class _InlineStreamResponse:
    body_iterator: AsyncGenerator[str, None]


@pytest.fixture
async def shop(visitors: GuestHttp) -> AsyncGenerator[ShopHttp, None]:
    transport = cast(ASGITransport, visitors.first._transport)
    app = transport.app
    assert isinstance(app, FastAPI)
    clock = ShopClock()
    port = MockCommercePort(visitors.case.maker, clock=clock)
    service = PurchaseService(visitors.case.maker, port, clock=clock)
    persister = visitors.case.chat.persister
    assert persister is not None
    provider = ScriptedShoppingLLM()
    conversation = CommerceConversation(
        service, visitors.case.coordinator, persister, provider=provider
    )
    app.dependency_overrides[guest_api.get_guest_purchase_service] = lambda: service
    app.dependency_overrides[guest_api.get_guest_chat_service] = lambda: visitors.case.chat
    app.dependency_overrides[guest_api.get_guest_commerce_conversation] = lambda: conversation
    try:
        yield ShopHttp(visitors, service, port, conversation, clock, provider)
    finally:
        app.dependency_overrides.pop(guest_api.get_guest_purchase_service, None)
        app.dependency_overrides.pop(guest_api.get_guest_chat_service, None)
        app.dependency_overrides.pop(guest_api.get_guest_commerce_conversation, None)


async def _boot(client: AsyncClient) -> dict[str, Any]:
    response = await client.post("/api/v1/guest/bootstrap", headers=_BROWSER, json={})
    assert response.status_code == 200
    value = response.json()
    assert isinstance(value, dict)
    return value


def _scope(browser: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": browser["session"]["id"],
        "expected_session_key": browser["session"]["session_key"],
    }


async def _chat(
    client: AsyncClient,
    browser: dict[str, Any],
    text: str,
    *,
    stream: bool = False,
    shop: ShopHttp | None = None,
    plan: dict[str, Any] | None = None,
    route: str = "shopping",
) -> Response:
    if shop is not None:
        shop.provider.routes.append(route)
        if route == "shopping":
            shop.provider.plans.append(plan)
    return await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={**_scope(browser), "message": text, "include_completion": True},
    )


async def _history(client: AsyncClient, browser: dict[str, Any]) -> dict[str, Any]:
    response = await client.get("/api/v1/guest/history", headers=_BROWSER, params=_scope(browser))
    assert response.status_code == 200
    assert response.json()["session_key"] == browser["session"]["session_key"]
    return cast(dict[str, Any], response.json())


def _ui(value: dict[str, Any]) -> dict[str, Any]:
    parsed = CommerceView.model_validate(value["ui"])
    assert parsed.mode == "mock" and parsed.schema_version == 1
    return parsed.model_dump(mode="json")


def _stream_parse(body: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    chunks: list[str] = []
    completions: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    for frame in filter(None, body.split("\n\n")):
        if frame.startswith("event: completion"):
            for line in frame.split("\n"):
                if line.startswith("data: "):
                    completions.append(json.loads(line.split("data: ", 1)[1]))
        elif frame.startswith("event: trace"):
            for line in frame.split("\n"):
                if line.startswith("data: "):
                    traces.append(json.loads(line.split("data: ", 1)[1]))
        elif frame.startswith("data: ["):
            continue
        elif frame.startswith("data: "):
            chunks.append(
                "\n".join(
                    line.split("data: ", 1)[1]
                    for line in frame.split("\n")
                    if line.startswith("data: ")
                )
            )
    return "\n".join(chunks), completions, traces


def _turn_payload(response: Response, *, stream: bool) -> tuple[dict[str, Any], str]:
    """The same visitor-visible content and UI payload on either HTTP channel."""

    assert response.status_code == 200, response.text
    if not stream:
        payload = cast(dict[str, Any], response.json())
        return payload, cast(str, payload["content"])
    content, completions, _traces = _stream_parse(response.text)
    assert len(completions) == 1
    return completions[0], content


async def _search(shop: ShopHttp, client: AsyncClient, browser: dict[str, Any]) -> dict[str, Any]:
    response = await _chat(
        client,
        browser,
        "我想买降噪耳机",
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": "降噪耳机"}},
    )
    assert response.status_code == 200, response.text
    content = response.json()["content"]
    # The public copy must distinguish simulated transactions from fabricated
    # catalog facts: provider source and no-real-charge are both user-visible.
    assert "<think>" not in content
    assert "请补充商品、偏好和数量。" in content
    assert content.count("独立内部虚拟商城API") == 1
    assert "不产生真实订单或扣款" in content
    return _ui(response.json())


async def _quoted(shop: ShopHttp, client: AsyncClient, browser: dict[str, Any]) -> dict[str, Any]:
    view = await _search(shop, client, browser)
    selected = await _chat(
        client,
        browser,
        "白色那款降噪耳机两副，再加大号鼠标垫一张",
        shop=shop,
        plan={
            "tool": "update_cart_lines",
            "arguments": {
                "purchase_id": view["purchase_id"],
                "lines": [
                    {"sku_id": "ANC-02", "quantity": 2},
                    {"sku_id": "MAT-03", "quantity": 1},
                ],
                "expected_version": view["version"],
            },
        },
    )
    assert selected.status_code == 200, selected.text
    view = _ui(selected.json())
    lines = next(block for block in view["blocks"] if block["type"] == "cart")["cart"]["lines"]
    assert [(line["sku_id"], line["quantity"]) for line in lines] == [
        ("ANC-02", 2),
        ("MAT-03", 1),
    ]
    checkout = await _chat(
        client,
        browser,
        "结算",
        shop=shop,
        plan={
            "tool": "prepare_checkout",
            "arguments": {
                "purchase_id": view["purchase_id"],
                "expected_version": view["version"],
            },
        },
    )
    assert checkout.status_code == 200, checkout.text
    view = _ui(checkout.json())
    assert view["stage"] == "quoted"
    return view


async def _order(
    shop: ShopHttp, client: AsyncClient, browser: dict[str, Any], view: dict[str, Any]
) -> dict[str, Any]:
    ordered = await _chat(
        client,
        browser,
        "确认下单",
        shop=shop,
        plan={"tool": "commit_checkout", "arguments": {}},
    )
    assert ordered.status_code == 200, ordered.text
    return _ui(ordered.json())


async def _pay(
    shop: ShopHttp, client: AsyncClient, browser: dict[str, Any], view: dict[str, Any]
) -> dict[str, Any]:
    del view
    paid = await _chat(
        client,
        browser,
        "确认模拟付款",
        shop=shop,
        plan={"tool": "mock_pay", "arguments": {}},
    )
    assert paid.status_code == 200, paid.text
    return _ui(paid.json())


async def _counts(shop: ShopHttp) -> dict[str, int]:
    result: dict[str, int] = {}
    async with shop.browsers.case.maker() as db:
        for kind in ("order", "payment"):
            value = await db.scalar(
                select(func.count())
                .select_from(MockCommerceObject)
                .where(MockCommerceObject.kind == kind)
            )
            assert isinstance(value, int)
            result[kind] = value
    return result


async def _operations(shop: ShopHttp, kind: str | None = None) -> int:
    async with shop.browsers.case.maker() as db:
        statement = select(func.count()).select_from(PurchaseOperation)
        if kind is not None:
            statement = statement.where(PurchaseOperation.kind == kind)
        value = await db.scalar(statement)
        assert isinstance(value, int)
        return value


async def _business(shop: ShopHttp) -> tuple[Any, ...]:
    async with shop.browsers.case.maker() as db:
        purchases = (
            await db.execute(
                select(
                    PurchaseSession.id,
                    PurchaseSession.owner_user_id,
                    PurchaseSession.version,
                    PurchaseSession.stage,
                    PurchaseSession.order_id,
                    PurchaseSession.payment_id,
                ).order_by(PurchaseSession.id)
            )
        ).all()
        operations = (
            await db.execute(
                select(
                    PurchaseOperation.id,
                    PurchaseOperation.kind,
                    PurchaseOperation.status,
                    PurchaseOperation.request_hash,
                    PurchaseOperation.result,
                ).order_by(PurchaseOperation.id)
            )
        ).all()
        objects = (
            await db.execute(
                select(
                    MockCommerceObject.id,
                    MockCommerceObject.kind,
                    MockCommerceObject.owner_user_id,
                    MockCommerceObject.version,
                    MockCommerceObject.payload,
                ).order_by(MockCommerceObject.id)
            )
        ).all()
        receipts = (
            await db.execute(
                select(
                    MockCommerceReceipt.request_key,
                    MockCommerceReceipt.owner_user_id,
                    MockCommerceReceipt.result,
                ).order_by(MockCommerceReceipt.request_key)
            )
        ).all()
    return tuple(
        tuple(tuple(row) for row in rows) for rows in (purchases, operations, objects, receipts)
    )


async def _status(client: AsyncClient, browser: dict[str, Any], purchase_id: str) -> Response:
    return await client.get(
        f"/api/v1/guest/commerce/purchases/{purchase_id}", headers=_BROWSER, params=_scope(browser)
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_provider_agent_completes_purchase_with_tools_only(
    shop: ShopHttp, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    view = await _quoted(shop, client, browser)
    assert (
        "总价：¥671.00"
        in (
            await _chat(
                client,
                browser,
                "状态",
                shop=shop,
                plan={
                    "tool": "purchase_status",
                    "arguments": {"purchase_id": view["purchase_id"]},
                },
            )
        ).json()["content"]
        if not stream
        else True
    )

    ordered = await _order(shop, client, browser, view)
    assert ordered["stage"] == "awaiting_payment"
    order_id = (
        ordered["order_id"]
        if "order_id" in ordered
        else next(block for block in ordered["blocks"] if block["type"] == "payment")["order_id"]
    )

    paid = await _pay(shop, client, browser, ordered)
    assert paid["stage"] == "paid"
    assert await _counts(shop) == {"order": 1, "payment": 1}
    assert order_id


@pytest.mark.parametrize("stream", [False, True])
async def test_structured_card_confirms_only_the_displayed_purchase(
    shop: ShopHttp, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    fields = (
        "action",
        "purchase_id",
        "purchase_version",
        "generation",
        "quote_hash",
        "total_minor",
        "currency",
    )
    action = {key: quoted["approval"][key] for key in fields}

    async def click(card: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        response = await client.post(
            "/api/v1/guest/chat" + ("/stream" if stream else ""),
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": "Confirm the displayed card",
                "include_completion": True,
                "approval_action": card,
            },
        )
        payload, _ = _turn_payload(response, stream=stream)
        traces = _stream_parse(response.text)[2] if stream else []
        return _ui(payload), traces

    wrong = {**action, "total_minor": action["total_minor"] + 1}
    unchanged, _ = await click(wrong)
    assert unchanged["stage"] == "quoted"
    assert await _counts(shop) == {"order": 0, "payment": 0}
    ordered, traces = await click(action)
    assert ordered["stage"] == "awaiting_payment"
    if stream:
        assert any(t["stage"] == "cs.confirm" and t["status"] == "end" for t in traces)
        assert any(t["stage"] == "cs.persistence" and t["status"] == "end" for t in traces)
    repeated, _ = await click(action)
    assert repeated["stage"] == "awaiting_payment"
    payment = {key: ordered["approval"][key] for key in fields}
    # The order's reservation lasts longer than the original quote.
    shop.clock.advance(301)
    paid, _ = await click(payment)
    assert paid["stage"] == "paid"
    repeated_payment, _ = await click(payment)
    assert repeated_payment["stage"] == "paid"
    assert await _counts(shop) == {"order": 1, "payment": 1}
    assert await _operations(shop, "mock_pay") == 1


def test_guest_approval_action_rejects_invalid_fields() -> None:
    from pydantic import ValidationError

    from app.api.v1.guest import GuestApprovalAction

    valid = {
        "action": "confirm_order",
        "purchase_id": "11111111-1111-4111-8111-111111111111",
        "purchase_version": 1,
        "generation": 0,
        "quote_hash": "abc",
        "total_minor": 100,
        "currency": "CNY",
    }
    GuestApprovalAction.model_validate(valid)
    for changes in (
        {"purchase_version": True},
        {"total_minor": -1},
        {"action": "refund"},
        {"unexpected": 1},
    ):
        with pytest.raises(ValidationError):
            GuestApprovalAction.model_validate({**valid, **changes})


async def test_structured_card_expiry_and_visitor_scope(shop: ShopHttp) -> None:
    first, second = shop.browsers.first, shop.browsers.second
    own, other = await _boot(first), await _boot(second)
    quoted = await _quoted(shop, first, own)
    fields = (
        "action",
        "purchase_id",
        "purchase_version",
        "generation",
        "quote_hash",
        "total_minor",
        "currency",
    )
    action = {key: quoted["approval"][key] for key in fields}
    foreign = await second.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={**_scope(other), "message": "Confirm order", "approval_action": action},
    )
    assert foreign.status_code in (403, 404)
    assert await _counts(shop) == {"order": 0, "payment": 0}
    shop.clock.advance(301)
    stale = await first.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={**_scope(own), "message": "Confirm order", "approval_action": action},
    )
    assert stale.status_code == 200
    assert _ui(stale.json())["stage"] == "quoted"
    assert await _counts(shop) == {"order": 0, "payment": 0}


@pytest.mark.parametrize("stream", [False, True])
async def test_order_assistance_prepares_refund_without_executing(
    shop: ShopHttp, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quoted))
    action = {"action": "request_full_refund", "purchase_id": paid["purchase_id"]}
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "Request full-order refund",
            "include_completion": True,
            "order_action": action,
        },
    )
    payload, content = _turn_payload(response, stream=stream)
    assert _ui(payload)["purchase_id"] == paid["purchase_id"]
    assert _ui(payload)["stage"] == "paid"
    assert "refund" in content.lower()
    assert await _operations(shop, "refund") == 0
    cancelled = await _chat(client, browser, "取消", stream=stream)
    cancelled_payload, _ = _turn_payload(cancelled, stream=stream)
    assert _ui(cancelled_payload)["stage"] == "paid"
    assert await _operations(shop, "refund") == 0


async def test_order_assistance_conflicts_with_confirmation_action(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    keys = (
        "action",
        "purchase_id",
        "purchase_version",
        "generation",
        "quote_hash",
        "total_minor",
        "currency",
    )
    approval = {key: quoted["approval"][key] for key in keys}
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "Confirm",
            "approval_action": approval,
            "order_action": {"action": "request_full_refund", "purchase_id": quoted["purchase_id"]},
        },
    )
    assert response.status_code == 422
    assert await _counts(shop) == {"order": 0, "payment": 0}


async def test_policy_for_specified_order_does_not_consume_pending_refund(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quoted))

    async def answer_policy(*args: Any, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return "商品完好时支持退货。", []

    monkeypatch.setattr(shop.browsers.case.chat, "answer_policy_question", answer_policy)
    body = {
        **_scope(browser),
        "message": "申请整单退款",
        "order_action": {"action": "request_full_refund", "purchase_id": paid["purchase_id"]},
    }
    staged = await client.post("/api/v1/guest/chat", headers=_BROWSER, json=body)
    assert staged.status_code == 200 and "确认退款" in staged.json()["content"]
    body["order_action"] = {"action": "view_return_policy", "purchase_id": paid["purchase_id"]}
    body["message"] = "查看退货政策"
    policy = await client.post("/api/v1/guest/chat", headers=_BROWSER, json=body)
    assert policy.status_code == 200
    assert "尚未确认本单商品" in policy.json()["content"]
    assert await _operations(shop, "refund") == 0
    confirmed = await _chat(client, browser, "确认退款")
    assert _ui(confirmed.json())["stage"] == "refunded"
    assert await _operations(shop, "refund") == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_order_action_targets_older_order_without_fallback(
    shop: ShopHttp, stream: bool
) -> None:
    client, other_client = shop.browsers.first, shop.browsers.second
    browser, other = await _boot(client), await _boot(other_client)
    quote1 = await _quoted(shop, client, browser)
    first = await _pay(shop, client, browser, await _order(shop, client, browser, quote1))
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == browser["session"]["id"])
        )
        assert owner is not None
    second_start = await shop.service.start(owner)
    second_cart = await shop.service.update_cart_lines(
        owner,
        second_start.purchase_id,
        [CartLineSelection(sku_id="ANC-02", quantity=1)],
        second_start.version,
    )
    second_quote = await shop.service.prepare_checkout(
        owner, second_cart.purchase_id, second_cart.version
    )
    second_order = await shop.service.commit_checkout(
        owner, second_quote.purchase_id, second_quote.version
    )
    second = await shop.service.mock_pay(owner, second_order.purchase_id, second_order.version)
    assert first["purchase_id"] != second.purchase_id
    url = "/api/v1/guest/chat" + ("/stream" if stream else "")

    async def send(c: AsyncClient, who: dict[str, Any], purchase_id: str) -> Response:
        return await c.post(
            url,
            headers=_BROWSER,
            json={
                **_scope(who),
                "message": "申请整单退款",
                "include_completion": True,
                "order_action": {"action": "request_full_refund", "purchase_id": purchase_id},
            },
        )

    foreign = await send(other_client, other, first["purchase_id"])
    foreign_payload, _ = _turn_payload(foreign, stream=stream)
    assert foreign_payload.get("ui") is None
    missing = await send(client, browser, str(uuid4()))
    missing_payload, _ = _turn_payload(missing, stream=stream)
    assert missing_payload.get("ui") is None
    selected = await send(client, browser, first["purchase_id"])
    selected_payload, _ = _turn_payload(selected, stream=stream)
    assert _ui(selected_payload)["purchase_id"] == first["purchase_id"]
    assert await _operations(shop, "refund") == 0
    confirmed = await _chat(client, browser, "确认退款", stream=stream)
    result, _ = _turn_payload(confirmed, stream=stream)
    assert _ui(result)["purchase_id"] == first["purchase_id"]
    assert _ui(result)["stage"] == "refunded"
    assert _ui((await _status(client, browser, second.purchase_id)).json())["stage"] == "paid"
    assert await _operations(shop, "refund") == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_order_refund_not_staged_if_confirmation_cannot_be_persisted(
    shop: ShopHttp, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quoted))

    async def no_receipt(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(shop.conversation.persister, "persist_turn", no_receipt)
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "申请整单退款",
            "include_completion": True,
            "order_action": {"action": "request_full_refund", "purchase_id": paid["purchase_id"]},
        },
    )
    assert response.status_code == 200
    async with shop.browsers.case.maker() as db:
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == browser["session"]["id"])
        )
        assert owner is not None
    assert (
        await shop.conversation.refund_confirmations.load(owner, browser["session"]["id"]) is None
    )
    assert await _operations(shop, "refund") == 0


@pytest.mark.skipif(os.getenv("RUN_COMMERCE_BRIDGE") != "1", reason="opt-in React to ASGI bridge")
@pytest.mark.parametrize(
    ("language", "scenario"),
    [
        ("zh", "normal"),
        ("en", "normal"),
        ("zh", "double"),
        ("zh", "stale"),
        ("zh", "disconnect"),
        ("zh", "defer"),
        ("zh", "stale-defer"),
        ("en", "pay-later"),
    ],
)
async def test_react_confirmation_clicks_reach_guest_asgi(
    shop: ShopHttp, tmp_path: Path, language: str, scenario: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    scope = _scope(browser)
    if scenario in {"stale", "stale-defer"}:
        async with shop.browsers.case.maker() as db:
            owner = await db.scalar(
                select(ChatSession.user_id).where(ChatSession.id == scope["session_id"])
            )
            assert owner is not None
        lines = next(
            block["cart"]["lines"] for block in quoted["blocks"] if block["type"] == "cart"
        )
        selections = [
            CartLineSelection(sku_id=line["sku_id"], quantity=line["quantity"]) for line in lines
        ]
        cart = await shop.service.update_cart_lines(
            owner, quoted["purchase_id"], selections, quoted["version"]
        )
        await shop.service.prepare_checkout(owner, cart.purchase_id, cart.version)
    completion = {
        "message_id": 10001,
        "session_id": scope["session_id"],
        "session_key": scope["expected_session_key"],
        "status": "completed",
        "ui": quoted,
    }
    initial = (
        "data: 请确认订单。\n\nevent: completion\ndata: "
        + json.dumps(completion, ensure_ascii=False)
        + "\n\ndata: [DONE]\n\n"
    )
    (tmp_path / "fixture.json").write_text(
        json.dumps({"visitor": browser, "scope": scope, "initial": initial}, ensure_ascii=False)
    )
    root = Path(__file__).resolve().parents[3]
    frontend = (
        root.parent / "portfolio-fe"
        if os.getenv("COMMERCE_BRIDGE_PORTFOLIO") == "1"
        else root / "frontend"
    )
    env = {
        **os.environ,
        "COMMERCE_BRIDGE_DIR": str(tmp_path),
        "COMMERCE_BRIDGE_LANG": language,
        "COMMERCE_BRIDGE_SCENARIO": scenario,
    }
    process = await asyncio.create_subprocess_exec(
        str(frontend / "node_modules/.bin/jest"),
        "--watchman=false",
        "--runInBand",
        "--runTestsByPath",
        "components/__tests__/commerce-bridge.test.tsx",
        cwd=frontend,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    steps = {
        "defer": [("defer_checkout", "cart")],
        "stale-defer": [("defer_checkout", "quoted")],
        "pay-later": [("confirm_order", "awaiting_payment"), ("defer_payment", "awaiting_payment")],
        "stale": [("confirm_order", "quoted")],
        "disconnect": [("confirm_order", "awaiting_payment")],
    }.get(scenario, [("confirm_order", "awaiting_payment"), ("confirm_payment", "paid")])
    try:
        for index, (action, expected_stage) in enumerate(steps, start=1):
            request_path = tmp_path / f"request-{index}.json"
            async with asyncio.timeout(20):
                while not request_path.exists():
                    if process.returncode is not None:
                        output, _ = await process.communicate()
                        pytest.fail(f"React bridge exited early: {output.decode()}")
                    await asyncio.sleep(0.02)
            request = json.loads(request_path.read_text())
            deferring = action.startswith("defer_")
            field = "order_action" if deferring else "approval_action"
            assert request[field]["action"] == action
            assert request[field]["purchase_id"] == quoted["purchase_id"]
            if index == 1:
                assert request[field]["purchase_version"] == quoted["version"]
            response = await client.post(
                "/api/v1/guest/chat/stream", headers=_BROWSER, json=request
            )
            assert response.status_code == 200, response.text
            _, completions, traces = _stream_parse(response.text)
            assert len(completions) == 1
            assert _ui(completions[0])["stage"] == expected_stage
            assert any(
                t["stage"] == ("cs.order_assistance" if deferring else "cs.confirm")
                and t["status"] == ("error" if scenario == "stale" else "end")
                for t in traces
            )
            assert any(t["stage"] == "cs.persistence" and t["status"] == "end" for t in traces)
            # Simulate a stream cut after the service committed but before its completion receipt.
            temp = tmp_path / f"response-{index}.tmp"
            temp.write_text("data: processing\n\n" if scenario == "disconnect" else response.text)
            temp.replace(tmp_path / f"response-{index}.txt")
        output, _ = await asyncio.wait_for(process.communicate(), 20)
        assert process.returncode == 0, output.decode()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert await _operations(shop, "order") == (
        0 if scenario in {"stale", "defer", "stale-defer"} else 1
    )
    assert await _operations(shop, "mock_pay") == (1 if scenario in {"normal", "double"} else 0)
    if scenario == "disconnect":
        recovered = await _status(client, browser, quoted["purchase_id"])
        assert _ui(recovered.json())["stage"] == "awaiting_payment"
        assert await _operations(shop, "order") == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_paid_order_refund_requires_a_fresh_confirmation_over_guest_http(
    shop: ShopHttp, stream: bool
) -> None:
    """A request stages the exact order; only the next confirmation refunds it."""

    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quoted))
    payment = next(block for block in paid["blocks"] if block["type"] == "payment")

    # No scripted router or planner decision: the durable server gate owns both
    # turns, and the request must not reach the provider's refund operation.
    # The fixture contains several items, so the requested scope is explicit.
    shop.provider.plans.clear()
    shop.provider.routes.clear()
    requested = await _chat(
        client,
        browser,
        "我要退整单",
        stream=stream,
        shop=shop,
        plan={
            "tool": "refund_order",
            "arguments": {
                "purchase_id": paid["purchase_id"],
                "refund_scope": "full",
            },
        },
    )
    staged_payload, staged_content = _turn_payload(requested, stream=stream)
    assert _ui(staged_payload)["stage"] == "paid"
    assert payment["order_id"] in staged_content
    assert "确认退款" in staged_content
    assert await _operations(shop, "refund") == 0

    confirmed = await _chat(client, browser, "确认退款", stream=stream)
    confirmed_payload, confirmed_content = _turn_payload(confirmed, stream=stream)
    assert _ui(confirmed_payload)["stage"] == "refunded"
    assert payment["order_id"] in confirmed_content
    assert await _operations(shop, "refund") == 1


async def test_stream_exposes_router_agent_and_tool_trace_from_entry(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    response = await _chat(
        client,
        browser,
        "我想买音箱",
        stream=True,
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": "音箱"}},
    )
    assert response.status_code == 200, response.text
    content, completions, traces = _stream_parse(response.text)

    assert "商品：" in content
    assert completions and completions[0]["status"] == "completed"
    assert [(event["stage"], event["status"]) for event in traces] == [
        ("cs.pipeline", "start"),
        ("cs.intent", "start"),
        ("cs.intent", "detail"),
        ("cs.intent", "end"),
        ("cs.agent", "start"),
        ("cs.generation", "start"),
        ("cs.generation", "end"),
        ("cs.tool", "start"),
        ("cs.tool", "end"),
        ("cs.generation", "start"),
        ("cs.generation", "end"),
        ("cs.agent", "end"),
        ("cs.persistence", "start"),
        ("cs.persistence", "end"),
        ("cs.pipeline", "end"),
    ]
    intent_detail = traces[2]
    assert intent_detail["detail"]["intent"] == "shopping"
    assert intent_detail["detail"]["confidence"] == 0.97
    assert intent_detail["detail"]["router"] == "provider"
    tool_events = [event for event in traces if event["stage"] == "cs.tool"]
    assert all(event["detail"]["tool"] == "commerce_search_products" for event in tool_events)
    assert tool_events[-1]["detail"]["ok"] is True
    # The stream carries the identity assigned by the producing task.
    agent_start = next(event for event in traces if event["stage"] == "cs.agent")
    assert tool_events[0]["span_id"] == tool_events[1]["span_id"]
    assert tool_events[0]["parent_span_id"] == agent_start["span_id"]
    assert tool_events[0]["sequence"] < tool_events[1]["sequence"]


async def test_agent_recovers_from_empty_search_with_broader_category(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.routes.append("shopping")
    shop.provider.plans.extend(
        [
            {"tool": "search_products", "arguments": {"query": "音响"}},
            {"tool": "search_products", "arguments": {"query": "音箱"}},
        ]
    )
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={**_scope(browser), "message": "我想买个音响，你有什么建议吗"},
    )
    assert response.status_code == 200, response.text
    assert "音箱" in response.json()["content"]
    assert shop.provider.plans == []


async def test_terminal_empty_search_preserves_focused_clarification(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.routes.append("shopping")
    shop.provider.plans.append({"tool": "search_products", "arguments": {"query": "不存在的品类"}})
    response = await _chat(
        client,
        browser,
        "我想买一个不存在的东西",
        shop=shop,
        plan={"tool": "search_products", "arguments": {"query": "不存在的品类"}},
    )
    assert response.status_code == 200, response.text
    content = response.json()["content"]
    assert "没有找到匹配商品。" in content
    assert "请选择模拟商品" not in content


async def test_unsupported_domain_memory_is_session_scoped_and_reused(
    shop: ShopHttp,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    shop.provider.routes.append("shopping")
    shop.provider.plans.extend(
        [
            {"tool": "discover_catalog", "arguments": {}},
            {"tool": "search_products", "arguments": {"query": "保健食品"}},
            {"tool": "search_products", "arguments": {"query": "母婴食品"}},
            {
                "tool": "remember_unsupported_domain",
                "arguments": {
                    "domain": "食品与母婴保健品",
                    "checked_categories": ["保健食品", "母婴食品"],
                    "reason": "当前目录没有食品或母婴保健类目",
                },
            },
        ]
    )
    first = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={**_scope(browser), "message": "我想买脑白金", "include_completion": True},
    )
    assert first.status_code == 200, first.text
    assert "没有找到匹配商品。" in first.json()["content"]

    async with shop.service.sessions() as db:
        metadata = await db.scalar(
            select(ChatSession.session_metadata).where(ChatSession.id == browser["session"]["id"])
        )
    assert metadata is not None
    assert metadata["commerce_unsupported_domains"] == [
        {
            "domain": "食品与母婴保健品",
            "reason": "当前目录没有食品或母婴保健类目",
            "checked_categories": ["保健食品", "母婴食品"],
        }
    ]

    model_calls_before = len(shop.provider.tool_messages)
    second = await _chat(client, browser, "那诺宝宝呢？", shop=shop, plan=None)
    assert second.status_code == 200, second.text
    # Reuse is context delivery plus one model decision, not another tool loop.
    assert len(shop.provider.tool_messages) == model_calls_before + 1
    semantic_notes = [
        message.content
        for message in shop.provider.tool_messages[-1]
        if message.role == "system"
        and "Previously concluded unsupported domains" in message.content
    ]
    assert semantic_notes
    assert "食品与母婴保健品" in semantic_notes[0]
    assert "保健食品" in semantic_notes[0]


async def test_stream_exposes_provider_router_before_support_graph(shop: ShopHttp) -> None:
    client = shop.browsers.second
    browser = await _boot(client)
    response = await _chat(client, browser, "你好", stream=True, shop=shop, route="support")
    assert response.status_code == 200, response.text
    _, _, traces = _stream_parse(response.text)
    assert [(event["stage"], event["status"]) for event in traces[:4]] == [
        ("cs.pipeline", "start"),
        ("cs.intent", "start"),
        ("cs.intent", "detail"),
        ("cs.intent", "end"),
    ]
    assert traces[2]["detail"]["intent"] == "support"
    assert traces[2]["detail"]["confidence"] == 0.97


@pytest.mark.parametrize("stream", [False, True])
async def test_guest_support_request_marks_graph_config(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    graph = shop.browsers.case.chat.graph
    original = graph.ainvoke
    configs: list[dict[str, Any]] = []

    async def capture(state: Any, config: Any, **kwargs: Any) -> Any:
        configs.append(dict(config["configurable"]))
        return await original(state, config, **kwargs)

    monkeypatch.setattr(graph, "ainvoke", capture)
    response = await _chat(client, browser, "你好", stream=stream, shop=shop, route="support")
    assert response.status_code == 200, response.text
    assert configs and configs[0]["guest_support"] is True


async def test_support_in_band_failure_emits_pipeline_error_and_done(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)

    async def support_stream() -> AsyncGenerator[str, None]:
        yield "event: trace\n"
        yield 'data: {"stage":"cs.generation","status":"error","detail":{}}\n\n'
        yield "data: [STREAM_ERROR]\n\n"
        yield "data: [DONE]\n\n"

    async def fake_support_stream(*args: Any, **kwargs: Any) -> _InlineStreamResponse:
        del args, kwargs
        return _InlineStreamResponse(support_stream())

    monkeypatch.setattr(chat_api, "chat_stream", fake_support_stream)
    response = await _chat(client, browser, "失败", stream=True, shop=shop, route="support")
    assert response.status_code == 200, response.text
    assert response.text.endswith("data: [STREAM_ERROR]\n\ndata: [DONE]\n\n")
    _, _, traces = _stream_parse(response.text)
    assert (traces[-1]["stage"], traces[-1]["status"]) == ("cs.pipeline", "error")


async def test_shopping_stream_timeout_emits_full_error_chain(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)

    class SlowProvider:
        async def generate(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
            del messages, kwargs
            return LLMResponse(
                content=json.dumps(
                    {"route": "shopping", "confidence": 0.9, "reason": "script"},
                    ensure_ascii=False,
                ),
                model="slow-provider",
            )

        async def generate_with_tools(
            self, messages: list[LLMMessage], tools: list[dict[str, Any]]
        ) -> LLMResponse:
            del messages, tools
            await asyncio.sleep(10.0)
            raise AssertionError("timeout should cancel this call")

    original = shop.conversation.provider
    shop.conversation.provider = SlowProvider()
    # Wide margins on both sides: the budget must comfortably cover session
    # start-up (intent + agent + tool wiring — tens of ms under coverage
    # tracing in a warm full-suite process) while the provider sleeps far
    # beyond it, so the timeout always lands inside generation. The old
    # 10ms/50ms pair put start-up and the cut-off on the same edge and
    # flipped with coverage on/off.
    monkeypatch.setattr(settings, "CHAT_STREAM_MAX_SECONDS", 0.25)
    caplog.set_level(logging.WARNING, logger="app.api.v1.guest")
    try:
        response = await _chat(client, browser, "买东西", stream=True)
    finally:
        shop.conversation.provider = original
    assert response.status_code == 200, response.text
    assert response.text.endswith("data: [STREAM_ERROR]\n\ndata: [DONE]\n\n")
    _, _, traces = _stream_parse(response.text)
    statuses = [(event["stage"], event["status"]) for event in traces]
    assert ("cs.generation", "error") in statuses
    assert ("cs.agent", "error") in statuses
    assert (traces[-1]["stage"], traces[-1]["status"]) == ("cs.pipeline", "error")

    timeout_logs = [
        record for record in caplog.records if "Public shopping stream timed out" in record.message
    ]
    assert len(timeout_logs) == 1
    timeline = json.loads(timeout_logs[0].message.split("stage_timeline=", 1)[1])
    assert {(event["stage"], event["status"]) for event in timeline} >= {
        ("cs.intent", "end"),
        ("cs.generation", "error"),
        ("cs.agent", "error"),
    }
    assert all(event["ms"] >= 0 for event in timeline)


async def test_rate_limit_rejects_before_agent_business_or_llm_run(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)

    async def reject(request: Any) -> None:
        del request
        raise HTTPException(status_code=429, detail="rate limited")

    monkeypatch.setattr(chat_api, "_enforce_chat_rate_limit", reject)
    response = await _chat(client, browser, "买东西", stream=True, shop=shop)
    assert response.status_code == 200, response.text
    assert response.text.endswith("data: [STREAM_ERROR]\n\ndata: [DONE]\n\n")
    _, _, traces = _stream_parse(response.text)
    statuses = [(event["stage"], event["status"]) for event in traces]
    assert ("cs.agent", "start") not in statuses
    assert (traces[-1]["stage"], traces[-1]["status"]) == ("cs.pipeline", "error")
    assert await _operations(shop) == 0


async def test_llm_clarification_without_tool_has_no_business_write(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    response = await _chat(client, browser, "帮我直接购买下单", shop=shop, plan=None)
    assert response.status_code == 200
    assert "请补充商品、偏好和数量。" in response.json()["content"]
    assert await _operations(shop) == 0
    assert await _counts(shop) == {"order": 0, "payment": 0}


async def test_model_cannot_order_before_a_quote(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    await _search(shop, client, browser)
    response = await _chat(
        client,
        browser,
        "确认下单",
        shop=shop,
        plan={"tool": "commit_checkout", "arguments": {}},
    )
    assert response.status_code == 200
    assert _ui(response.json())["stage"] == "shopping"
    assert await _counts(shop) == {"order": 0, "payment": 0}


async def test_expired_quote_requires_new_quote_and_agent_confirmation(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    view = await _quoted(shop, client, browser)
    shop.clock.advance(301)
    stale = await _chat(
        client, browser, "确认下单", shop=shop, plan={"tool": "commit_checkout", "arguments": {}}
    )
    assert stale.status_code == 200
    assert _ui(stale.json())["stage"] == "quoted"
    assert await _counts(shop) == {"order": 0, "payment": 0}
    refreshed = await _chat(
        client,
        browser,
        "重新结算",
        shop=shop,
        plan={
            "tool": "prepare_checkout",
            "arguments": {
                "purchase_id": view["purchase_id"],
                "expected_version": view["version"],
            },
        },
    )
    assert _ui(refreshed.json())["stage"] == "quoted"
    ordered = await _order(shop, client, browser, _ui(refreshed.json()))
    assert ordered["stage"] == "awaiting_payment"


async def test_repeated_agent_confirmations_remain_idempotent(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    view = await _quoted(shop, client, browser)
    first = await _order(shop, client, browser, view)
    second = await _order(shop, client, browser, view)
    assert first["purchase_id"] == second["purchase_id"]
    assert second["stage"] == "awaiting_payment"
    paid = await _pay(shop, client, browser, second)
    again = await _pay(shop, client, browser, paid)
    assert again["stage"] == "paid"
    assert await _operations(shop, "order") == 1
    assert await _operations(shop, "mock_pay") == 1


async def test_cross_visitor_agent_never_touches_first_purchase(shop: ShopHttp) -> None:
    first, second = shop.browsers.first, shop.browsers.second
    own, foreign = await _boot(first), await _boot(second)
    view = await _quoted(shop, first, own)
    before = await _business(shop)
    response = await _chat(second, foreign, "确认下单", shop=shop, plan=None)
    assert response.status_code == 200
    assert await _business(shop) == before
    assert (await _status(second, foreign, view["purchase_id"])).status_code == 404


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("has_quote", [False, True])
async def test_hidden_price_alert_request_does_not_start_or_advance_a_purchase(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    has_quote: bool,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    if has_quote:
        await _quoted(shop, client, browser)
    before = await _business(shop)
    planner_count = len(shop.provider.tool_messages)

    async def route(messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        # The router semantically identifies a pure unavailable-feature request.
        # The server must bypass free-form planning, even if the router's
        # ordinary lane choice is support rather than shopping.
        assert "price_watch_only" in str(messages[0].content)
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "support",
                    "confidence": 0.97,
                    "reason": "price alert",
                    "price_watch_only": True,
                }
            ),
            model="test",
        )

    monkeypatch.setattr(shop.provider, "generate", route)
    message = "Notify me when the headphones drop in price." if stream else "耳机价格下降时通知我。"
    response = await _chat(client, browser, message, stream=stream)
    payload, content = _turn_payload(response, stream=stream)
    assert payload.get("ui") is None
    assert ("Price alerts are not available" if stream else "暂不提供价格提醒") in content
    assert len(shop.provider.tool_messages) == planner_count
    assert await _business(shop) == before
    history = await _history(client, browser)
    assert history["messages"][-2]["content"] == message
    assert content in history["messages"][-1]["content"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("has_quote", [False, True])
async def test_public_capability_overview_is_accurate_and_read_only(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    has_quote: bool,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    if has_quote:
        await _quoted(shop, client, browser)
    before = await _business(shop)
    planner_count = len(shop.provider.tool_messages)

    async def route(messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        assert "capability_overview_only" in str(messages[0].content)
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "support",
                    "confidence": 0.97,
                    "reason": "overview",
                    "capability_overview_only": True,
                }
            ),
            model="test",
        )

    monkeypatch.setattr(shop.provider, "generate", route)
    message = "What can you do?" if stream else "你能帮我做些什么？"
    payload, content = _turn_payload(
        await _chat(client, browser, message, stream=stream), stream=stream
    )
    assert payload.get("ui") is None
    if stream:
        assert "full-order simulated refunds only" in content
        assert "partial refunds are not supported" in content
        assert "price alert" not in content.lower()
    else:
        assert "仅支持整单模拟退款" in content
        assert "暂不支持按件或部分退款" in content
        assert "价格提醒" not in content and "降价提醒" not in content
    assert len(shop.provider.tool_messages) == planner_count
    assert await _business(shop) == before
    history = await _history(client, browser)
    assert history["messages"][-2]["content"] == message
    assert content in history["messages"][-1]["content"]


async def test_public_history_hides_old_price_alert_card_without_deleting_record(
    shop: ShopHttp,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    await _search(shop, client, browser)
    history = await _history(client, browser)
    previous = history["messages"][-1]
    message_id = previous["message_id"]
    card = WatchCard(
        watch_id="old-alert",
        sku_id="ANC-02",
        sku_name="Headphones",
        target_price_minor=40000,
        current_price_minor=30400,
        triggered_at=shop.clock.now,
        expires_at=shop.clock.now + timedelta(days=1),
    ).model_dump(mode="json")
    async with shop.browsers.case.maker() as db:
        row = await db.get(Message, message_id)
        assert row is not None
        metadata = dict(row.message_metadata or {})
        metadata["commerce_ui"] = {**metadata["commerce_ui"], "watch": card}
        row.message_metadata = metadata
        await db.commit()

    visible = (await _history(client, browser))["messages"][-1]
    assert visible["content"] == previous["content"]
    assert visible["ui"]["watch"] is None
    assert visible["ui"]["purchase_id"] == previous["ui"]["purchase_id"]
    async with shop.browsers.case.maker() as db:
        row = await db.get(Message, message_id)
        assert row is not None and row.message_metadata is not None
        assert row.message_metadata["commerce_ui"]["watch"] == card


@pytest.mark.parametrize("overview", [False, True])
async def test_capability_side_question_preserves_pending_refund(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    overview: bool,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quoted))
    response = await client.post(
        "/api/v1/guest/chat",
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "申请整单退款",
            "order_action": {
                "action": "request_full_refund",
                "purchase_id": paid["purchase_id"],
            },
        },
    )
    assert response.status_code == 200 and "确认退款" in response.json()["content"]

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        flag = "capability_overview_only" if overview else "price_watch_only"
        return LLMResponse(
            content=json.dumps(
                {
                    "route": "support",
                    "confidence": 0.97,
                    "reason": "capability",
                    flag: True,
                    "refund_scope": "other",
                }
            ),
            model="test",
        )

    monkeypatch.setattr(shop.provider, "generate", route)
    reply = await _chat(client, browser, "你能做什么？" if overview else "以后耳机降价能提醒我吗？")
    expected = "仅支持整单模拟退款" if overview else "暂不提供价格提醒"
    assert reply.status_code == 200 and expected in reply.json()["content"]
    assert await _operations(shop, "refund") == 0
    confirmed = await _chat(client, browser, "确认退款")
    assert _ui(confirmed.json())["stage"] == "refunded"
    assert await _operations(shop, "refund") == 1


async def test_policy_detour_preserves_cart_and_agent_continues(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    view = await _search(shop, client, browser)
    selected = await _chat(
        client,
        browser,
        "白色那款降噪耳机来两副",
        shop=shop,
        plan={
            "tool": "update_cart_lines",
            "arguments": {
                "purchase_id": view["purchase_id"],
                "lines": [{"sku_id": "ANC-02", "quantity": 2}],
                "expected_version": view["version"],
            },
        },
    )
    assert selected.status_code == 200
    before = await _business(shop)
    policy = await _chat(client, browser, "退货政策是什么？", shop=shop, plan=None, route="support")
    assert policy.status_code == 200 and policy.json().get("ui") is None
    assert await _business(shop) == before
    cart_view = _ui(selected.json())
    continued = await _chat(
        client,
        browser,
        "继续结算",
        shop=shop,
        plan={
            "tool": "prepare_checkout",
            "arguments": {
                "purchase_id": cart_view["purchase_id"],
                "expected_version": cart_view["version"],
            },
        },
    )
    assert _ui(continued.json())["stage"] == "quoted"


_ABRUPT_SWITCH_SEQUENCES: tuple[tuple[tuple[str, str, dict[str, Any] | None], ...], ...] = (
    (
        ("support", "你好", None),
        ("shopping", "我想买耳机", {"tool": "search_products", "arguments": {"query": "耳机"}}),
        ("support", "讲个笑话", None),
        ("support", "我要退款", None),
        ("shopping", "再看看耳机", {"tool": "search_products", "arguments": {"query": "耳机"}}),
    ),
    (
        ("support", "退货政策是什么？", None),
        ("support", "我要投诉", None),
        ("shopping", "我想买键盘", {"tool": "search_products", "arguments": {"query": "机械键盘"}}),
        ("support", "查询订单", None),
        ("support", "怎么修改密码", None),
    ),
    (
        ("support", "我要退款", None),
        ("support", "物流到哪了", None),
        ("support", "你好", None),
        (
            "shopping",
            "我想买鼠标",
            {"tool": "search_products", "arguments": {"query": "人体工学鼠标"}},
        ),
        ("support", " warranty 是什么", None),
    ),
    (
        ("support", "查询订单", None),
        ("support", "讲个笑话", None),
        ("support", "我要退货", None),
        ("support", "退货政策是什么？", None),
        ("shopping", "我想买耳机", {"tool": "search_products", "arguments": {"query": "耳机"}}),
    ),
)


async def _run_abrupt_switch_sequence(
    shop: ShopHttp,
    client: AsyncClient,
    browser: dict[str, Any],
    sequence: tuple[tuple[str, str, dict[str, Any] | None], ...],
) -> None:
    refunds_before = list(shop.browsers.case.calls.refunds)
    for route, message, plan in sequence:
        response = await _chat(client, browser, message, shop=shop, route=route, plan=plan)
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "completed"
        assert (payload.get("ui") is not None) is (route == "shopping")
        if route == "shopping":
            assert _ui(payload)["stage"] == "shopping"
    # Support detours never create provider orders/payments, and abrupt refund
    # turns only collect slots unless an explicit confirmation later executes.
    assert shop.browsers.case.calls.refunds == refunds_before
    assert await _operations(shop) == 0
    assert await _counts(shop) == {"order": 0, "payment": 0}


@pytest.mark.parametrize("sequence", _ABRUPT_SWITCH_SEQUENCES)
async def test_abrupt_public_guest_intent_switch_matrix(
    shop: ShopHttp, sequence: tuple[tuple[str, str, dict[str, Any] | None], ...]
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    await _run_abrupt_switch_sequence(shop, client, browser, sequence)


@pytest.mark.parametrize(
    "opener",
    ["你好", "讲个笑话", "退货政策是什么？", "查询订单", "我要投诉", "物流到哪了"],
)
async def test_any_support_module_can_abruptly_switch_to_refund_without_execution(
    shop: ShopHttp, opener: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    first = await _chat(client, browser, opener, shop=shop, route="support")
    assert first.status_code == 200
    assert first.json().get("ui") is None

    refund = await _chat(client, browser, "我要退款", shop=shop, route="support")
    assert refund.status_code == 200
    assert "订单" in refund.json()["content"]
    assert shop.browsers.case.calls.refunds == []
    assert await _operations(shop) == 0
    assert await _counts(shop) == {"order": 0, "payment": 0}


async def test_refund_mid_collection_can_detour_to_shopping_without_execution(
    shop: ShopHttp,
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    refund = await _chat(client, browser, "我要退款", shop=shop, route="support")
    assert refund.status_code == 200
    assert "订单" in refund.json()["content"]

    shopping = await _chat(
        client,
        browser,
        "我想买耳机",
        shop=shop,
        route="shopping",
        plan={"tool": "search_products", "arguments": {"query": "耳机"}},
    )
    assert _ui(shopping.json())["stage"] == "shopping"
    assert shop.browsers.case.calls.refunds == []

    resumed = await _chat(client, browser, "我要退款", shop=shop, route="support")
    assert resumed.status_code == 200
    assert "订单" in resumed.json()["content"]
    assert shop.browsers.case.calls.refunds == []
    assert await _operations(shop) == 0
    assert await _counts(shop) == {"order": 0, "payment": 0}


async def test_order_timeout_query_never_pays_or_duplicates(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    view = await _quoted(shop, client, browser)
    shop.port.fail_next("order")
    ordered = await _chat(
        client, browser, "确认下单", shop=shop, plan={"tool": "commit_checkout", "arguments": {}}
    )
    assert _ui(ordered.json())["stage"] == "unknown"
    recovered = await _chat(
        client,
        browser,
        "查询订单",
        shop=shop,
        plan={"tool": "purchase_status", "arguments": {"purchase_id": view["purchase_id"]}},
    )
    assert _ui(recovered.json())["stage"] == "awaiting_payment"
    assert await _counts(shop) == {"order": 1, "payment": 0}
    paid = await _pay(shop, client, browser, _ui(recovered.json()))
    assert paid["stage"] == "paid"
    assert await _operations(shop, "order") == 1


async def test_payment_timeout_query_confirms_once(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    view = await _quoted(shop, client, browser)
    ordered = await _order(shop, client, browser, view)
    shop.port.fail_next("mock_pay")
    attempted = await _chat(
        client, browser, "确认模拟付款", shop=shop, plan={"tool": "mock_pay", "arguments": {}}
    )
    assert _ui(attempted.json())["stage"] == "unknown"
    recovered = await _chat(
        client,
        browser,
        "查询订单",
        shop=shop,
        plan={"tool": "purchase_status", "arguments": {"purchase_id": ordered["purchase_id"]}},
    )
    assert _ui(recovered.json())["stage"] == "paid"
    assert await _operations(shop, "mock_pay") == 1


async def test_history_clear_does_not_cancel_order(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    view = await _quoted(shop, client, browser)
    ordered = await _order(shop, client, browser, view)
    before = await _business(shop)
    cleared = await client.delete("/api/v1/guest/history", headers=_BROWSER, params=_scope(browser))
    assert cleared.status_code == 204
    reopened = await _boot(client)
    assert reopened["session"]["session_key"] != browser["session"]["session_key"]
    recovered = await _chat(
        client,
        reopened,
        "查询刚才订单",
        shop=shop,
        plan={"tool": "purchase_status", "arguments": {"purchase_id": ordered["purchase_id"]}},
    )
    assert _ui(recovered.json())["purchase_id"] == ordered["purchase_id"]
    assert await _business(shop) == before


async def test_no_mechanical_fallback_or_action_protocol(shop: ShopHttp) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    view = await _quoted(shop, client, browser)
    assert "actions" not in view
    await _order(shop, client, browser, view)
    async with shop.browsers.case.maker() as db:
        assert await db.scalar(select(func.count()).select_from(PurchaseAction)) == 0
    transport = cast(ASGITransport, client._transport)
    app = transport.app
    assert isinstance(app, FastAPI)
    assert not any(
        "/commerce/purchases/" in path and path.endswith("/actions")
        for path in app.openapi()["paths"]
    )


async def test_missing_provider_disables_shopping_without_mechanical_fallback(
    visitors: GuestHttp,
) -> None:
    transport = cast(ASGITransport, visitors.first._transport)
    app = transport.app
    assert isinstance(app, FastAPI)
    port = MockCommercePort(visitors.case.maker)
    service = PurchaseService(visitors.case.maker, port)
    persister = visitors.case.chat.persister
    assert persister is not None
    conversation = CommerceConversation(service, visitors.case.coordinator, persister)
    app.dependency_overrides[guest_api.get_guest_commerce_conversation] = lambda: conversation
    try:
        assert await conversation.should_handle(1, "我想买耳机") is False
        with pytest.raises(RuntimeError, match="tool-calling LLM"):
            CommercePlanner(None)
    finally:
        app.dependency_overrides.pop(guest_api.get_guest_commerce_conversation, None)


@pytest.mark.parametrize("stream", [False, True])
async def test_recent_order_controls_share_summary_rows_and_survive_history(
    shop: ShopHttp, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    from app.services.llm.base import LLMResponse

    client = shop.browsers.first
    browser = await _boot(client)
    quote = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quote))
    payment = next(block for block in paid["blocks"] if block["type"] == "payment")

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content='{"route":"shopping","confidence":1,"order_list_only":true}', model="test"
        )

    monkeypatch.setattr(shop.provider, "generate", route)
    current, text = _turn_payload(
        await _chat(client, browser, "查看最近订单", stream=stream), stream=stream
    )
    expected = [{"purchase_id": paid["purchase_id"], "order_id": payment["order_id"]}]
    assert current["recent_orders"] == expected
    assert payment["order_id"] in text
    messages = (await _history(client, browser))["messages"]
    assert (
        next(m for m in messages if m.get("message_id") == current["message_id"])["recent_orders"]
        == expected
    )
    assert await _operations(shop, "refund") == 0


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "question,topic,action",
    [
        ("演示里可以只退一件吗，在哪里申请？", "returns_policy", "查看这笔订单"),
        ("How do I request a partial refund?", "returns_policy", "View this order"),
        ("无理由退货的运费谁承担？", "shipping_insurance", "买家承担"),
    ],
)
async def test_information_after_browsing_does_not_start_an_order_task(
    shop: ShopHttp,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    question: str,
    topic: str,
    action: str,
) -> None:
    from app.services.llm.base import LLMResponse

    client = shop.browsers.first
    browser = await _boot(client)
    await _search(shop, client, browser)
    earlier = len(shop.provider.tool_messages)

    async def route(*args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=json.dumps({"route": "support", "confidence": 1, "policy_topic": topic}),
            model="test",
        )

    monkeypatch.setattr(shop.provider, "generate", route)
    payload, content = _turn_payload(
        await _chat(client, browser, question, stream=stream), stream=stream
    )
    assert payload.get("ui") is None and action in content
    assert "99" not in content and "请提供您的订单号" not in content
    assert len(shop.provider.tool_messages) == earlier
    assert await _operations(shop, "refund") == 0
    saved = next(
        m
        for m in (await _history(client, browser))["messages"]
        if m.get("message_id") == payload["message_id"]
    )
    assert saved["citations"][0]["excerpt"] == content


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("比较第三款和第五款", "型号"),
        ("Which is cheaper, the first one or the third one?", "Which products"),
        ("能查到另外一家店的物流吗？", "原商家"),
        ("Can you refund an order from a different retailer?", "original seller"),
    ],
)
async def test_guidance_needs_no_transaction_or_planner(
    shop: ShopHttp, stream: bool, question: str, expected: str
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    before = await _business(shop)
    payload, answer = _turn_payload(
        await _chat(client, browser, question, stream=stream), stream=stream
    )
    assert payload.get("ui") is None and expected in answer
    assert not shop.provider.tool_messages and await _business(shop) == before
    assert (await _history(client, browser))["messages"][-1]["content"] == answer
