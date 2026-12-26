"""Independent recovery and outcome checks for explicit and typed approval."""

import asyncio
from typing import Any

import pytest

from app.models.database.session import ChatSession
from app.models.schemas.commerce import CartLineSelection
from app.tests.evaluation.test_guest_commerce_flow import (
    _BROWSER,
    _boot,
    _operations,
    _order,
    _pay,
    _quoted,
    _scope,
    _status,
    _stream_parse,
    _turn_payload,
    _ui,
)
from app.tests.evaluation.test_guest_commerce_flow import case as case
from app.tests.evaluation.test_guest_commerce_flow import shop as shop
from app.tests.evaluation.test_guest_commerce_flow import visitors as visitors

_FIELDS = (
    "action",
    "purchase_id",
    "purchase_version",
    "generation",
    "quote_hash",
    "total_minor",
    "currency",
)


def action_from(view: dict[str, Any]) -> dict[str, Any]:
    return {key: view["approval"][key] for key in _FIELDS}


@pytest.mark.parametrize("stream", [False, True])
async def test_old_order_click_does_not_replace_target_with_policy_blocked_cart(shop, stream):
    client = shop.browsers.first
    browser = await _boot(client)
    quoted = await _quoted(shop, client, browser)
    paid = await _pay(shop, client, browser, await _order(shop, client, browser, quoted))
    async with shop.browsers.case.maker() as db, db.begin():
        session = await db.get(ChatSession, browser["session"]["id"])
        owner = session.user_id
        session.session_metadata = {
            **(session.session_metadata or {}),
            "shopping_context": {
                "fields": {},
                "policy_requirement": "必须支持拆封试听后退货",
            },
        }
    next_purchase = await shop.service.start(owner)
    cart = await shop.service.update_cart_lines(
        owner,
        next_purchase.purchase_id,
        [CartLineSelection(sku_id="ANC-02", quantity=1)],
        next_purchase.version,
    )
    before = await _operations(shop)
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "确认下单",
            "include_completion": True,
            "approval_action": action_from(quoted),
        },
    )
    payload, content = _turn_payload(response, stream=stream)
    assert _ui(payload)["purchase_id"] == paid["purchase_id"]
    assert _ui(payload)["stage"] == "paid"
    assert "变化" in content
    assert await _operations(shop) == before
    assert (await shop.service.status(owner, cart.purchase_id)).version == cart.version


@pytest.mark.parametrize("stream", [False, True])
async def test_expired_approval_reply_only_offers_requote(shop, stream):
    client = shop.browsers.first
    browser = await _boot(client)
    quote = await _quoted(shop, client, browser)
    shop.clock.advance(301)
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "确认下单",
            "include_completion": True,
            "approval_action": action_from(quote),
        },
    )
    payload, content = _turn_payload(response, stream=stream)
    assert _ui(payload)["approval"] is None
    assert "重新核算" in content
    assert "请回复“确认下单”" not in content
    assert await _operations(shop, "order") == 0


@pytest.mark.parametrize("structured", [False, True])
async def test_lost_payment_receipt_reports_error_until_original_status_query(shop, structured):
    client = shop.browsers.first
    browser = await _boot(client)
    quote = await _quoted(shop, client, browser)
    ordered = await _order(shop, client, browser, quote)
    shop.port.fail_next("mock_pay")
    body = {**_scope(browser), "message": "确认支付", "include_completion": True}
    if structured:
        body["approval_action"] = action_from(ordered)
    response = await client.post("/api/v1/guest/chat/stream", headers=_BROWSER, json=body)
    payload, content = _turn_payload(response, stream=True)
    assert _ui(payload)["stage"] == "unknown"
    assert "尚未确认" in content
    _, _, events = _stream_parse(response.text)
    confirm = [event for event in events if event["stage"] == "cs.confirm"]
    assert confirm[-1]["status"] == "error"
    assert confirm[-1]["detail"]["stage"] == "unknown"
    original = _ui((await _status(client, browser, ordered["purchase_id"])).json())
    assert original["purchase_id"] == ordered["purchase_id"] and original["stage"] == "paid"
    assert await _operations(shop, "mock_pay") == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_expired_reservation_rejects_payment_card(shop, stream):
    client = shop.browsers.first
    browser = await _boot(client)
    quote = await _quoted(shop, client, browser)
    ordered = await _order(shop, client, browser, quote)
    shop.clock.advance(901)
    response = await client.post(
        "/api/v1/guest/chat" + ("/stream" if stream else ""),
        headers=_BROWSER,
        json={
            **_scope(browser),
            "message": "确认支付",
            "include_completion": True,
            "approval_action": action_from(ordered),
        },
    )
    payload, content = _turn_payload(response, stream=stream)
    assert _ui(payload)["stage"] == "expired"
    assert _ui(payload)["approval"] is None and "预留已过期" in content
    assert await _operations(shop, "mock_pay") == 0


async def test_concurrent_card_clicks_advance_only_one_stage(shop):
    client = shop.browsers.first
    browser = await _boot(client)
    quote = await _quoted(shop, client, browser)

    async def click_twice(view: dict[str, Any]):
        body = {**_scope(browser), "message": "Confirm", "approval_action": action_from(view)}
        responses = await asyncio.gather(
            *[client.post("/api/v1/guest/chat", headers=_BROWSER, json=body) for _ in range(2)]
        )
        assert any(response.status_code == 200 for response in responses)
        assert all(response.status_code in {200, 409, 423} for response in responses)
        return _ui((await _status(client, browser, view["purchase_id"])).json())

    ordered = await click_twice(quote)
    assert ordered["stage"] == "awaiting_payment"
    assert await _operations(shop, "order") == 1
    assert await _operations(shop, "mock_pay") == 0
    paid = await click_twice(ordered)
    assert paid["stage"] == "paid"
    assert await _operations(shop, "order") == 1
    assert await _operations(shop, "mock_pay") == 1


async def test_original_status_does_not_reactivate_unverified_policy_quote(shop):
    client = shop.browsers.first
    browser = await _boot(client)
    quote = await _quoted(shop, client, browser)
    before = await _operations(shop)
    async with shop.browsers.case.maker() as db, db.begin():
        session = await db.get(ChatSession, browser["session"]["id"])
        session.session_metadata = {
            **(session.session_metadata or {}),
            "shopping_context": {
                "fields": {},
                "policy_requirement": "必须支持拆封试听后退货",
            },
        }

    async def model_must_not_run(*args, **kwargs):
        raise AssertionError("A read-only status query may not call the model")

    shop.provider.generate = model_must_not_run
    for url in (
        f"/api/v1/guest/commerce/purchases/{quote['purchase_id']}",
        "/api/v1/guest/commerce/purchases/active",
    ):
        response = await client.get(url, headers=_BROWSER, params=_scope(browser))
        assert response.status_code == 200
        view = _ui(response.json())
        status = next(block for block in view["blocks"] if block["type"] == "status")
        assert view["purchase_id"] == quote["purchase_id"] and view["version"] == quote["version"]
        assert view["approval"] is None and status["blocked_approval_reason"] == "policy_unverified"
        assert "必要条件" in status["message"]
    assert await _operations(shop) == before
