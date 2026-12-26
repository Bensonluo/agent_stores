"""Recover an expired quote for the selected purchase without ordering."""

from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.models.database.commerce import PurchaseSession
from app.models.database.session import ChatSession
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    _boot,
    _operations,
    _quoted,
    _scope,
    _status,
    _stream_parse,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_conversations import visitors as visitors
from app.tests.evaluation.test_human_conversation import case as case


@pytest.mark.parametrize("stream", [False, True])
async def test_expired_quote_can_only_be_refreshed_for_exact_version(
    shop: Any, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    shop.clock.advance(301)
    status = _ui((await _status(client, browser, quoted["purchase_id"])).json())
    assert status["stage"] == "quoted" and status["approval"] is None
    assert "报价已过期或不可用" in next(
        b["message"] for b in status["blocks"] if b["type"] == "status"
    )
    url = "/api/v1/guest/chat" + ("/stream" if stream else "")

    async def refresh(purchase_id: str, version: int):
        return await client.post(
            url,
            headers=_BROWSER,
            json={
                **_scope(browser),
                "message": "重新核算这笔购买",
                "include_completion": True,
                "order_action": {
                    "action": "refresh_quote",
                    "purchase_id": purchase_id,
                    "purchase_version": version,
                },
            },
        )

    before = await _operations(shop, "quote")
    wrong = await refresh(quoted["purchase_id"], quoted["version"] - 1)
    wrong_payload, wrong_text = _turn_payload(wrong, stream=stream)
    assert _ui(wrong_payload)["purchase_id"] == quoted["purchase_id"]
    assert "状态已变化" in wrong_text
    assert await _operations(shop, "quote") == before

    renewed = await refresh(quoted["purchase_id"], status["version"])
    payload, text = _turn_payload(renewed, stream=stream)
    fresh = _ui(payload)
    assert "新报价" in text
    assert fresh["purchase_id"] == quoted["purchase_id"]
    assert fresh["version"] > quoted["version"] and fresh["approval"] is not None
    assert await _operations(shop, "quote") == before + 1
    assert await _operations(shop, "order") == 0
    assert await _operations(shop, "mock_pay") == 0
    if stream:
        _, _, traces = _stream_parse(renewed.text)
        assert any(t["stage"] == "cs.checkout" and t["status"] == "end" for t in traces)

    keys = (
        "action",
        "purchase_id",
        "purchase_version",
        "generation",
        "quote_hash",
        "total_minor",
        "currency",
    )
    old = {key: quoted["approval"][key] for key in keys}
    rejected = await client.post(
        url,
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "确认下单",
            "include_completion": True,
            "approval_action": old,
        },
    )
    _, text = _turn_payload(rejected, stream=stream)
    assert "变化" in text
    assert await _operations(shop, "order") == 0

    unknown = await refresh(str(uuid4()), 0)
    if stream:
        assert "[STREAM_ERROR]" in unknown.text
    else:
        assert unknown.status_code == 404
    assert await _operations(shop, "quote") == before + 1


@pytest.mark.parametrize("stream", [False, True])
async def test_refresh_is_bound_to_requested_purchase_when_another_is_active(
    shop: Any, stream: bool
) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    async with shop.browsers.case.maker() as db, db.begin():
        owner = await db.scalar(
            select(ChatSession.user_id).where(ChatSession.id == browser["session"]["id"])
        )
        row = await db.get(PurchaseSession, quoted["purchase_id"])
        assert row is not None
        row.active_slot = None
    another = await shop.service.start(owner)
    assert another.purchase_id != quoted["purchase_id"]
    old_status = _ui((await _status(client, browser, quoted["purchase_id"])).json())
    assert old_status["approval"] is None
    assert (
        next(b for b in old_status["blocks"] if b["type"] == "status")["blocked_approval_reason"]
        == "inactive_purchase"
    )
    before = await _operations(shop, "quote")
    url = "/api/v1/guest/chat" + ("/stream" if stream else "")
    response = await client.post(
        url,
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "重新核算这笔购买",
            "include_completion": True,
            "order_action": {
                "action": "refresh_quote",
                "purchase_id": quoted["purchase_id"],
                "purchase_version": quoted["version"],
            },
        },
    )
    payload, _ = _turn_payload(response, stream=stream)
    assert _ui(payload)["purchase_id"] == quoted["purchase_id"]
    assert _ui(payload)["approval"] is None
    assert (
        next(b for b in _ui(payload)["blocks"] if b["type"] == "status")["blocked_approval_reason"]
        == "inactive_purchase"
    )
    assert (await shop.service.status(owner, another.purchase_id)).version == another.version
    assert await _operations(shop, "quote") == before + 1
    assert await _operations(shop, "order") == 0
    assert await _operations(shop, "mock_pay") == 0
    # Even a card copied from the underlying service cannot reactivate an
    # inactive quote. The currently active purchase is untouched.
    historical = await shop.service.status(owner, quoted["purchase_id"])
    assert historical.approval is not None
    keys = (
        "action",
        "purchase_id",
        "purchase_version",
        "generation",
        "quote_hash",
        "total_minor",
        "currency",
    )
    forbidden = await client.post(
        url,
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "确认下单",
            "include_completion": True,
            "approval_action": {key: getattr(historical.approval, key) for key in keys},
        },
    )
    rejected, _ = _turn_payload(forbidden, stream=stream)
    assert (
        _ui(rejected)["purchase_id"] == quoted["purchase_id"] and _ui(rejected)["approval"] is None
    )
    assert await _operations(shop, "order") == 0


@pytest.mark.parametrize("stream", [False, True])
async def test_refresh_cannot_bypass_unverified_policy_requirement(shop: Any, stream: bool) -> None:
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    shop.clock.advance(301)
    async with shop.browsers.case.maker() as db, db.begin():
        row = await db.get(ChatSession, browser["session"]["id"])
        assert row is not None
        row.session_metadata = {
            **(row.session_metadata or {}),
            "shopping_context": {
                "fields": {},
                "policy_requirement": "必须支持拆封试听后退货",
            },
        }
    before = await _operations(shop, "quote")
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "重新核算这笔购买",
            "include_completion": True,
            "order_action": {
                "action": "refresh_quote",
                "purchase_id": quoted["purchase_id"],
                "purchase_version": quoted["version"],
            },
        },
    )
    payload, text = _turn_payload(response, stream=stream)
    assert "尚未确认" in text
    assert _ui(payload)["purchase_id"] == quoted["purchase_id"]
    assert _ui(payload)["approval"] is None
    assert await _operations(shop, "quote") == before
    assert await _operations(shop, "order") == 0
    if stream:
        _, _, traces = _stream_parse(response.text)
        assert any(t["stage"] == "cs.policy_gate" and t["status"] == "error" for t in traces)
